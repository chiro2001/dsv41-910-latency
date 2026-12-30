"""W2 with pre-existing shared outputs. Same shapes and mailbox contract as T6."""
from datetime import timedelta
from pathlib import Path
import argparse
import ctypes as c
import json
import os
import random
from statistics import median
import sys
import numpy as np

HERE = Path(__file__).resolve().parent


def schedule(ids, rank, group):
    if (type(group) is not int or group not in (1,2,8)
            or type(rank) is not int or not 0<=rank<group):
        raise ValueError('Invalid group or rank')
    if not isinstance(ids,np.ndarray) or ids.shape != (40,6,6) or not np.issubdtype(ids.dtype,np.integer):
        raise ValueError('Expected 40 layers of six rows with six integer expert IDs')
    if ids.min()<0 or ids.max()>=384 or np.any(np.diff(np.sort(ids),axis=2)==0):
        raise ValueError('Out of range or duplicate expert')
    # bincount rejects uint64 even when every ID fits. Convert only after bounds checks.
    ids=ids.astype(np.int64,copy=False)
    tags = np.full((40,36),-1,dtype=np.int32)
    idx = np.full_like(tags,-1)
    for j,layer in enumerate(ids.reshape(40,36)):
        counts = np.bincount(np.unique(layer)//48,minlength=8)
        owner=rank
        if group<8:
            owner=int(counts.argmax())
            if rank:
                # Ties for both extrema still need two distinct logical owners.
                counts[owner]=37
                owner=int(counts.argmin())
        active = np.flatnonzero(layer//48==owner)
        order = active[np.argsort(layer[active],kind='stable')]
        local = layer[order]%48
        idx[j,order] = np.arange(len(order))
        tags[j,:len(order)] = local*256+np.bincount(local,minlength=48)[local]
    return np.stack([tags,idx],axis=1)


def library(path):
    fn = c.CDLL(str(path.resolve(strict=True))).column_run
    fn.argtypes = [c.c_void_p]*14+[c.c_int,c.c_void_p,c.c_int]
    fn.restype = None
    return fn


def reserve_output(out):
    if not out.is_dir() or any(out.glob('log*.npy')) or any(out.glob('rank*.json')):
        raise ValueError('Create a fresh output directory for each run')
    # Keep the marker after a failure to exclude partial or simultaneous reruns.
    (out/'.column-run').touch(exist_ok=False)


def main(a):
    if not __debug__:
        raise RuntimeError('Run without -O to keep all probe checks enabled')
    r, size = int(os.getenv('LOCAL_RANK','0')), a.world
    if a.steps<1 or a.pairs<2:
        raise ValueError('Need at least one step and two timed pairs')
    if os.getenv('TASK_QUEUE_ENABLE')!='0' or int(os.getenv('WORLD_SIZE','1'))!=size:
        raise RuntimeError('Check TASK_QUEUE_ENABLE and group size')
    data=np.load(a.routes,allow_pickle=False)
    if not isinstance(data,np.ndarray) or data.ndim!=4 or len(data)<2:
        raise ValueError('Expected route samples from at least two steps')
    if a.ladder:
        from ladder import workload
        plans=[workload(ids,r,size,kind=='uniform') for ids in data[:a.steps] for kind in ('uniform','bucket')]
    else:
        if size==4:
            raise ValueError('Only the ladder supports four devices')
        plans=[schedule(ids,r,size) for ids in data[:a.steps]]
    modes=3 if a.ladder else 7
    if (4+len(plans)*(4+2*a.pairs))*40>np.iinfo(np.int32).max:
        raise ValueError('Replay count would overflow the generation counter')
    if r==0:
        reserve_output(a.out)
    import torch
    import torch_npu  # noqa: F401
    import torch.distributed as dist
    assert torch.npu.device_count() == size
    torch.set_num_threads(1)
    torch.npu.set_device(r)
    stream = torch.npu.Stream()
    torch.npu.set_stream(stream)
    assert torch.npu.get_device_name(r)=='Ascend910_9382' and torch.npu.get_device_limit(r)['cube_core_num']==24
    if size>1:
        dist.init_process_group('gloo',timeout=timedelta(seconds=120))
        assert dist.get_rank()==r and dist.get_world_size()==size
    if size==2:
        sys.path.insert(0,str(HERE.parent/'comm8_fanout'))
        from ipc import Window
        w=Window(dist.group.WORLD)
        w.open()
        table=[0]*16
        table[r^1], table[8+(r^1)] = w.remote.value, w.local.value
        release=w.release
    elif size in (4,8):
        from column_ipc import open_table
        table,release=open_table(r,stream,size)
    else:
        table=[0]*16
    tables=[torch.tensor([x+i*212992 if x else 0 for x in table],dtype=torch.int64,device='npu') for i in range(modes)]
    def barrier():
        stream.synchronize()
        if size>1: dist.barrier()
    torch.manual_seed(610+r)
    rng=random.Random(7205)
    def rand(*shape):
        return torch.randint(-127,128,shape,dtype=torch.int8,device='npu')
    if a.ladder:
        fn=library(a.lib/f'ladder{size}.so')
    elif a.split:
        from column_split import CONFIGS
        if size!=8:
            raise ValueError('Split publication sweep requires eight peers')
        fn=library(a.lib/'split8.so')
    else:
        fn, trace = [library(a.lib/f'{name}{size}.so') for name in ('col','trace')]
    # Deliberately exercise the same three protocols on both extremes.
    stress=np.broadcast_to(np.arange(36).reshape(1,6,6),(40,6,6)).copy()
    empty,full=schedule(stress,1,2),schedule(stress,0,2)
    dup=schedule(stress%6,0,2)
    plans=[empty,full,dup]+plans
    weights=[rand(48,80,2304,32) for _ in range(40)]
    ds=torch.full((48,5120),2.**-15,device='npu').view(torch.int32).long()
    mid=rand(40,36,2304)
    bias=torch.randn((48,5120),device='npu')
    sm=torch.rand((40,36),device='npu')+.01
    p=torch.randn((40,6,6),device='npu')
    shared=torch.randn((40,6,5120),dtype=torch.bfloat16,device='npu')
    indices=torch.from_numpy(plans[0]).npu()
    raw=torch.empty((7,40,72,5120),dtype=torch.float16,device='npu')
    out=torch.empty((7,40,6,5120),dtype=torch.bfloat16,device='npu')
    logs=torch.zeros((7,40,60,16),dtype=torch.int64,device='npu')
    states=torch.zeros((7,1024*1024),dtype=torch.uint8,device='npu')
    calls=np.zeros(modes,dtype=np.int64)
    def launch(mode,op):
        for j in range(40):
            ts=(mid[j],indices[j,0],weights[j],ds,raw[mode,j],bias,sm[j],indices[j,1],p[j],
                out[mode,j],shared[j],tables[mode],states[mode])
            op(stream.npu_stream,*(v.data_ptr() for v in ts),r,logs[mode,j].data_ptr(),mode)
    def check():
        state=states[:,266240:266240+96*128].cpu().numpy().view(np.int32).reshape(7,96,32)
        producers=states[5:7,300032:300032+20*128].cpu().numpy().view(np.int32).reshape(2,20,32)
        if not (a.split or a.ladder) and (np.any(producers[:,:,0]!=calls[5:7,None]*40) or producers[:,:,1:].any()):
            raise ValueError('Inconsistent Cube release generation')
        for m,count in enumerate(calls):
            used=24 if a.ladder else CONFIGS[m][0] if a.split else (40 if m>=2 and m!=6 else 24)
            if (not np.all(state[m,:used,0]==count*40) or state[m,used:].any() or state[m,:used,1:].any()):
                raise ValueError(('Generation or peer error',m,int(count),state[m,:,0].tolist()))
    barrier()
    for m in range(modes):
        launch(m,fn)
        calls[m]+=1
        barrier()
    check()
    graphs=[]
    for m in range(modes):
        g=torch.npu.NPUGraph()
        with torch.npu.graph(g,stream=stream): launch(m,fn)
        graphs.append(g)
    barrier()
    check()
    timings=[]
    samples=[]
    checked=0
    for step,plan in enumerate(plans):
        indices.copy_(torch.from_numpy(plan))
        shared.normal_()
        mid.random_(-127,128)
        raw.fill_(0); out.fill_(float('nan'))
        barrier()
        for m in range(modes):
            graphs[m].replay()
            calls[m]+=1
        barrier()
        check()
        ref=out[0].view(torch.int16)
        assert torch.isfinite(out[0]).all().item()
        golden=out[0]
        if a.ladder and size>1:
            bits=ref.cpu().contiguous().view(torch.uint8)
            parts=[torch.empty_like(bits) for _ in range(size)]
            dist.all_gather(parts,bits)
            parts=[v.view(torch.bfloat16) for v in parts]
            while len(parts)>1:
                parts=[(u.float()+v.float()).bfloat16() for u,v in zip(parts[0::2],parts[1::2])]
            golden=parts[0].to(out.device)
        for m in range(1,modes):
            for name,aa,bb in [('local',raw[m],raw[0]),('final',out[m],golden)]:
                diff=(aa.view(torch.int16)!=bb.view(torch.int16)).sum().item()
                if diff:
                    raise RuntimeError((name,step,m,diff))
        checked+=ref.numel()
        if step<3: continue
        if not (a.split or a.ladder):
            for m in range(1,modes):
                launch(m,trace); calls[m]+=1
            barrier()
            check()
            for m in range(1,modes):
                assert torch.equal(out[m].view(torch.int16).cpu(),ref.cpu())
            samples.append(logs.cpu().numpy())
        times=[[] for _ in range(modes)]
        for rep in range(a.pairs+1):
            order=list(range(modes))
            rng.shuffle(order)
            for m in order+order[::-1]:
                barrier()
                t0,t1=(torch.npu.Event(enable_timing=True) for _ in range(2))
                t0.record(); graphs[m].replay();t1.record()
                calls[m]+=1
                stream.synchronize()
                if rep: times[m].append(t0.elapsed_time(t1))
        check()
        rows=torch.tensor(times,dtype=torch.float64)
        if size>1: dist.all_reduce(rows,op=dist.ReduceOp.MAX)
        timings.append([median(v) for v in rows.tolist()])
        if not r: print(step,timings[-1],flush=True)
    check()
    barrier()
    if size>1:
        release()
        dist.destroy_process_group()
    if not (a.split or a.ladder):
        with (a.out/f'log{r}.npy').open('xb') as f:
            np.save(f,np.stack(samples),allow_pickle=False)
    with (a.out/f'rank{r}.json').open('x') as f:
        row=dict(group=size,pairs=a.pairs,checked=checked,times=timings,calls=calls.tolist())
        if a.ladder:
            import hashlib
            row['ladder']='local-batch4-batch7'
            row['routes']=hashlib.sha256(data[:a.steps].astype('<i8').tobytes()).hexdigest()
        json.dump(row,f,allow_nan=False)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    opt=p.add_mutually_exclusive_group()
    opt.add_argument('--split',action='store_true')
    opt.add_argument('--ladder',action='store_true')
    p.add_argument('--world',type=int,choices=(1,2,4,8),required=True)
    p.add_argument('--lib',type=Path,required=True)
    p.add_argument('--routes',type=Path,required=True)
    p.add_argument('--steps',type=int,default=10)
    p.add_argument('--pairs',type=int,default=3)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    main(args)
