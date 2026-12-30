"""Short EP8 scale test. Start with torchrun, one visible DIE per process.
Use the matching EP binding and stagger library for the selected grid. Does not instantiate vLLM.
"""
import argparse
from collections import Counter
from datetime import timedelta
import json
import os
from pathlib import Path
from statistics import median


def assign(row, cap, layer, world, rank, layout):
    if layout=='fixed':
        return row,0
    if layout=='owners':
        return row,rank*cap
    if layout!='even':
        raise ValueError(layout)
    # Keep unowned routes outside all participating ranks. Repack each unique
    # expert once, including all its duplicate hits. Never split a hit group.
    hist=Counter(e for e in row if e<cap*world)
    order=sorted(hist,key=lambda e:(-hist[e],e))
    mapping={e:((j+layer)%world)*cap+j//world for j,e in enumerate(order)}
    return [mapping.get(e,e) for e in row],rank*cap


def worker(args):
    import numpy as np
    import torch
    import torch_npu
    import torch.distributed as dist
    rank=int(os.environ['LOCAL_RANK'])
    world=int(os.environ['WORLD_SIZE'])
    assert world in (1,2,4,8) and torch.npu.device_count()==world
    assert os.environ.get('HCCL_DETERMINISTIC')=='true'
    torch.set_num_threads(1)
    torch.npu.set_device(rank)
    torch.npu.config.allow_internal_format=True
    torch.ops.load_library(str(args.binding))
    ops=torch.ops.lxr_ep8
    # Keep the same public ABI and T5 path as runner/cores910.py.
    grid20=args.grid==20
    modes={6:(128,0 if grid20 else 6,512,4,4),
           5:(256,2,256,2,5) if grid20 else (192,6,256,2,4)}
    stream=torch.npu.Stream()
    torch.npu.set_stream(stream)
    if world>1:
        dist.init_process_group('hccl',timeout=timedelta(seconds=120))
        assert dist.get_rank()==rank
    torch.manual_seed(777)
    with np.load(args.routes,allow_pickle=False) as data:
        rows=data['target128'][args.step].tolist()+data['draft128'][args.step].tolist()
    assert [len(v) for v in rows]==[36]*40+[15]*3
    def mat(e,k,n):
        w=torch.randint(-128,128,(e,k,n//2),dtype=torch.int8,device='npu')
        w=torch_npu.npu_format_cast(w,29).view(torch.int32).contiguous()
        sc=torch.full((e,n),0x3b800000,dtype=torch.int64,device='npu')
        if n==5120:sc=sc[:,None,:]
        return w,sc,torch.zeros((e,n),dtype=torch.float32,device='npu')
    banks=[(mat(e,5120,4608),mat(e,2304,5120)) for e in (48,48,48,48,16,16,16)]
    inputs=[torch.randn(t,5120,device='npu').bfloat16() for t in [6]*81+[5]*7]
    probs={t:torch.full((t,k),1/k,device='npu') for t,k in [(6,6),(5,3)]}
    data={}
    def test(key,layout,comm):
        seq=[]
        load=[]
        for i,row in enumerate(rows):
            t,e,k=(6,48,6) if i<40 else (5,16,3)
            labels,first=assign(row,e,i,world,rank,layout or 'fixed')
            ids=torch.tensor(labels,dtype=torch.int32,device='npu').view(t,k)
            seq.append((ids,first,t,banks[i%4 if i<40 else i-36]))
            load.append(len({v for v in labels if first<=v<first+e}))
        def run():
            ys=[]
            for j,x in enumerate(inputs):
                if layout and ((j<=80 and j>=2 and j%2==0) or j in (83,85,87)):
                    i=(j-2)//2 if j<=80 else 40+(j-83)//2
                    ids,first,t,(u,d)=seq[i]
                    width,sched,down,ds,split=modes[t]
                    mid,sm,idx,tags=ops.up(ys[-1],ids,*u,first,width,sched)
                    raw=ops.down(mid,tags,d[0],d[1],down,ds)
                    y=ops.combine(raw,d[2],sm,idx,tags,probs[t],split,x)
                else:
                    y=x.clone()
                if comm:
                    dist.all_reduce(y)
                ys.append(y)
            return ys
        for _ in range(2):ref=run()
        stream.synchronize()
        ref=torch.cat(ref).cpu()
        assert ref.isfinite().all() and ref.abs().max()>0
        if not layout:
            expected=torch.cat(inputs).cpu()
            if not comm or world==1:assert torch.equal(ref,expected)
            else:assert torch.allclose(ref.float(),expected.float()*world,rtol=0.02,atol=1e-6)
        g=torch.npu.NPUGraph()
        with torch.npu.graph(g,stream=stream):
            out=run()
        g.replay()
        stream.synchronize()
        assert torch.equal(torch.cat(out).cpu(),ref),key
        if world>1:dist.barrier()
        stream.synchronize()
        pairs=[]
        for _ in range(args.repeats+6):
            a,b=(torch.npu.Event(enable_timing=True) for _ in range(2))
            a.record()
            g.replay()
            b.record()
            pairs.append((a,b))
        stream.synchronize()
        assert torch.equal(torch.cat(out).cpu(),ref),key
        values=[round(a.elapsed_time(b),6) for a,b in pairs[6:]]
        data[key]=dict(ms=values,active=load if layout else [])
        if rank==0:print('EP_SCALE',world,key,round(median(values),4),flush=True)

    with torch.inference_mode(), torch.npu.stream(stream):
        for layout in (None,'fixed','owners','even'):
            name=layout or 'clone'
            test(name,layout,False)
            if world>1:test(name+'_ar',layout,True)
        if world>1:
            for layout in ('even','owners','fixed',None):
                test((layout or 'clone')+'_ar2',layout,True)
        test('fixed2','fixed',False)
    if world>1:
        dist.barrier()
        dist.destroy_process_group()
    with (args.out/f'r{rank}.json').open('x') as f:
        json.dump(dict(rank=rank,world=world,step=args.step,grid=args.grid,cases=data),f,allow_nan=False)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--binding',type=Path,required=True)
    p.add_argument('--routes',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--grid',type=int,choices=(20,24),default=24)
    p.add_argument('--step',type=int,default=0)
    p.add_argument('--repeats',type=int,default=40)
    if not __debug__:p.error('Assertions must be enabled')
    args=p.parse_args()
    if args.repeats<1 or args.step<0:p.error('Expected nonnegative step and positive repeats')
    worker(args)
