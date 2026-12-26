"""Run from probes/w4a8. Compare the same mHC + quantized Q_A/KV boundary."""
import ctypes as c
import json
import os
from pathlib import Path
import random
import statistics as st
import sys

import torch
import torch_npu
from chain import buffers,launch


def hybrid(key):
    assert os.environ.get('TASK_QUEUE_ENABLE')=='0'
    if key=='stock':
        return launch,7
    family,mode=key.split('_')
    assert family in ('asc','pto') and mode in ('early','overlap','serial')
    lib=c.CDLL(str(Path(os.environ.get('HYBRID_LIB','../pypto910/libhybrid.so')).resolve()))
    fn=getattr(lib,family+'_roll')
    fn.argtypes=launch.argtypes
    fn.restype=None
    return fn,dict(early=7,overlap=8,serial=9)[mode]


@torch.inference_mode()
def bench(t,seed,stream):
    layers=40
    data=buffers(t,stream,layers,seed)
    inp,weights,ws,nz,buf,q,sx,ab,args,s,keep,gen=data
    results=[*buf,q,sx,keep[2],ab]
    keys=['stock','asc_serial','pto_serial','asc_overlap','pto_overlap','asc_early','pto_early']
    def run(op,mode):
        for p in args:
            op(s,t,1,mode,p)
    graphs={}
    for key in keys:
        op,mode=hybrid(key)
        run(op,mode)
        stream.synchronize()
        graph=torch.npu.NPUGraph()
        with torch.npu.graph(graph,stream=stream):
            run(op,mode)
        graphs[key]=graph
    def check(i):
        for a in inp[:2]:
            a.normal_()
        for key in keys:
            for x in results:
                x.fill_(37)
            graphs[key].replay()
            stream.synchronize()
            actual=[x.cpu() for x in results]
            if key=='stock':
                ref=actual
                assert all(torch.isfinite(x).all() for x in ref)
                # Independently reconstruct the full first and last INT32 projections.
                for layer in [0,layers-1]:
                    weight=keep[1][layer].cpu().transpose(1,2).reshape(-1,5120)[:1792]
                    expected=ref[5][layer].int() @ weight.int().T
                    assert torch.equal(expected,ref[7][layer])
            for j,(x,y) in enumerate(zip(actual,ref)):
                assert torch.equal(x,y),(i,t,key,j,(x!=y).sum().item(),x.flatten()[:3],y.flatten()[:3])
        print('checked',seed,t,i,len(keys),sum(x.numel() for x in ref),flush=True)
    check(0)
    rng=random.Random(seed+t)
    stats={key:[] for key in keys}
    modes=keys[:]
    for i in range(-6,61):
        rng.shuffle(modes)
        ev={}
        for k in modes:
            a,b=torch.npu.Event(enable_timing=True),torch.npu.Event(enable_timing=True)
            a.record()
            for _ in range(3):
                graphs[k].replay()
            b.record()
            ev[k]=a,b
        stream.synchronize()
        if i>=0:
            for k,(a,b) in ev.items():
                stats[k].append(round(1000*a.elapsed_time(b)/(3*layers),5))
    check(1)
    for k,us in stats.items():
        print(json.dumps(dict(seed=seed,t=t,mode=k,avg=st.mean(us),median=st.median(us),us=us)),flush=True)


if __name__=='__main__':
    torch.npu.set_device(0)
    torch.npu.config.allow_internal_format=True
    assert c.CDLL('libascendcl.so').aclrtSetOpExecuteTimeOut(8)==0
    stream=torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        for t in (6,5):
            bench(t,int(sys.argv[1]),stream)
