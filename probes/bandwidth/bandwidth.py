"""Read a ~5.66 GB working set. Verify every per-block checksum before and after timing."""
import argparse
import ctypes as ct
import json
import os
from pathlib import Path
import random
import statistics

import torch
import torch_npu

@torch.inference_mode()
def run(repeats,seed):
    props=torch.npu.get_device_properties(0)
    blocks=int(props.vector_core_num)
    assert blocks in (40,48),blocks
    stream=torch.npu.current_stream()
    f=ct.CDLL(str(Path(__file__).with_name('libread.so'))).lx_bw
    f.argtypes=[ct.c_void_p]*3+[ct.c_int]*4
    f.restype=None
    # 40 and 48 divide 86400. No padding, random nonconstant input.
    per=32768
    count=86400*per
    gen=torch.Generator(device='npu').manual_seed(seed)
    x=torch.empty((2700,32*per),device='npu',dtype=torch.int16)
    for chunk in x.split(300,dim=0):
        chunk.random_(-1,2,generator=gen)
    x=x.view(-1)
    assert x.numel()==count
    configs=[(d,c) for d in (8192,16384,32768) for c in (0,1)]
    expectations={}
    for d,c in configs:
        if d in expectations:continue
        # Native reductions on bounded slices avoid indexing beyond INT32_MAX.
        step=blocks*d
        assert count%step==0 and count//step<32768
        partial=torch.zeros((step,),device='npu',dtype=torch.int32)
        for chunk in x.split(step*216,dim=0):
            partial.add_(chunk.view(-1,step).int().sum(0,dtype=torch.int32))
        expectations[d]=partial.cpu()
    out={};graphs={};ev={}
    def check(d,c):
        got=out[d,c].cpu().int()
        ref=expectations[d]
        assert (got!=0).any() and torch.equal(got,ref), (d,c,int((got!=ref).sum()),got[:6],ref[:6])
    for d,c in configs:
        y=out[d,c]=torch.empty(blocks*d,device='npu',dtype=torch.int16)
        steps=count//(blocks*d)
        def launch():
            f(stream.npu_stream,x.data_ptr(),y.data_ptr(),blocks,d,steps,c)
        launch()
        stream.synchronize()
        check(d,c)
        graph=torch.npu.NPUGraph()
        with torch.npu.graph(graph,stream=stream):
            launch()
        graphs[d,c]=graph
        ev[d,c]=[torch.npu.Event(enable_timing=True) for _ in range(2)]
    rng=random.Random(seed)
    records={k:[] for k in configs}
    for i in range(-3,repeats):
        for k in rng.sample(configs,len(configs)):
            a,b=ev[k];a.record();graphs[k].replay();b.record()
        stream.synchronize()
        if i<0:continue
        for k,(a,b) in ev.items():records[k].append(round(a.elapsed_time(b),6))
    for (d,c),ms in records.items():
        check(d,c)
        median=statistics.median(ms)
        print(json.dumps(dict(device=props.name,blocks=blocks,bytes=count*2,seed=seed,tile=d*2,bypass=bool(c),
                   checked=blocks*d,median_ms=median,read_tb_s=count*2/median/1.e9,ms=ms)),flush=True)
if __name__=='__main__':
    if not __debug__ or os.environ.get('TASK_QUEUE_ENABLE')!='0':
        raise RuntimeError('Run with assertions and TASK_QUEUE_ENABLE=0')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('repeats',type=int,nargs='?',default=96)
    parser.add_argument('seed',type=int,nargs='?',default=14055)
    args=parser.parse_args()
    if args.repeats<1:
        parser.error('repeats must be positive')
    torch.npu.set_device(0)
    with torch.npu.stream(torch.npu.Stream()):
        run(args.repeats,args.seed)
