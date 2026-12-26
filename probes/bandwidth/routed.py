"""Read tiled, route-selected expert weights. No GEMM, HCCL or sampling."""
import argparse
import ctypes as ct
import json
import os
from pathlib import Path
import random
import statistics

import numpy as np
import torch
import torch_npu
from geometry import CASES, ORDER, CHUNK, checksum, load, tables, plans, pack, per_block, pool_size


def storage(seed, units):
    d=CHUNK//2
    gen=torch.Generator(device='npu').manual_seed(seed)
    x=torch.empty((units,d),device='npu',dtype=torch.int16)
    ref=np.empty((units,32),dtype=np.int16)
    pos=0
    for part in x.split(16384,dim=0):
        part.random_(-1,2,generator=gen)
        ends=torch.cat([part[:,:16].contiguous(),part[:,-16:].contiguous()],1)
        ref[pos:pos+len(part)]=ends.cpu().numpy()
        pos+=len(part)
    assert pos==units and ref.min()==-1 and ref.max()==1
    return x,ref


@torch.inference_mode()
def run(args):
    props=torch.npu.get_device_properties(0)
    blocks=int(props.vector_core_num)
    assert blocks in (40,48),blocks
    stream=torch.npu.current_stream()
    f=ct.CDLL(str(Path(__file__).with_name('libread.so'))).lx_routes
    f.argtypes=[ct.c_void_p]*4+[ct.c_int]*3
    f.restype=None
    cases=ORDER if args.order else CASES
    units=max(pool_size(ep) for ep,_ in cases)
    if torch.npu.mem_get_info()[0]<units*CHUNK+5*2**30:
        raise RuntimeError('Need at least 39 GiB free on one idle device')
    x,ref=storage(args.seed,units)
    width=per_block(blocks)
    meta=torch.zeros((86,blocks,width),device='npu',dtype=torch.int32)
    out=torch.empty((86,blocks,32),device='npu',dtype=torch.int16)
    ptrs=[(a.data_ptr(),b.data_ptr()) for a,b in zip(meta,out)]
    def launch():
        for a,b in ptrs:
            f(stream.npu_stream,x.data_ptr(),a,b,units,blocks,width)
    launch()
    stream.synchronize()
    assert not out.cpu().any()
    g=torch.npu.NPUGraph()
    with torch.npu.graph(g,stream=stream):
        launch()
    a,b=[torch.npu.Event(enable_timing=True) for _ in range(2)]
    rng=random.Random(args.seed)
    ids=rng.sample(range(256),args.trials)
    for length in (128,2048):
        traces=load(args.routes,length)
        data={key:tables(traces,*key) for key in cases}
        records={key:([],[]) for key in cases}
        for t,i in enumerate(ids):
            for key in rng.sample(cases,len(cases)):
                segments=plans(data[key],key[0],i)
                schedule=pack(segments,blocks)
                assert schedule.min()>=0 and schedule.max()<units
                meta.copy_(torch.from_numpy(schedule))
                out.fill_(-31000)
                if t==0:
                    for _ in range(3):
                        g.replay()
                    out.fill_(-31000)
                a.record()
                g.replay()
                b.record()
                stream.synchronize()
                ms=round(a.elapsed_time(b),6)
                assert ms>0
                actual=out.cpu().numpy()
                expected=checksum(segments,blocks,ref)
                if not np.array_equal(actual,expected):
                    at=tuple(np.argwhere(actual!=expected)[0])
                    raise ValueError((key,i,at,actual[at],expected[at]))
                records[key][0].append(sum(p.size for p in segments)*CHUNK)
                records[key][1].append(ms)
        for (ep,policy),(vol,ms) in records.items():
            print(json.dumps(dict(device=props.name,blocks=blocks,units=units,tile=CHUNK,seed=args.seed,
                length=length,ep=ep,policy=policy,route_ids=ids,bytes=vol,checked=out.numel()*len(ids),
                median_ms=statistics.median(ms),mean_ms=statistics.mean(ms),read_tb_s=sum(vol)/sum(ms)/1.e9,
                ms=ms)),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--routes',type=Path,default=Path(__file__).resolve().parents[1]/'w4a8/routes.npz')
    parser.add_argument('--trials',type=int,default=64)
    parser.add_argument('--seed',type=int,default=1226)
    parser.add_argument('--order',action='store_true',help='cross sorting with removal of duplicate expert IDs on TP8')
    args=parser.parse_args()
    if not __debug__ or not 1<=args.trials<=256 or os.environ.get('TASK_QUEUE_ENABLE')!='0':
        raise RuntimeError('Use 1..256 trials, assertions and TASK_QUEUE_ENABLE=0')
    torch.npu.set_device(0)
    with torch.npu.stream(torch.npu.Stream()):
        run(args)
