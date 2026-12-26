"""TP8 mHC/Q_A+KV local handoff test, comparing every materialized output."""
import ctypes as ct
import os,json,random,statistics as st
from pathlib import Path

import torch
import torch_npu
from mix import launch


def pair(mode):
    assert os.environ['TASK_QUEUE_ENABLE']=='0' and mode in range(24)
    fn=ct.CDLL(str(Path('librollpair.so').resolve())).roll_pair
    fn.argtypes=launch.argtypes
    fn.restype=None
    return fn,mode


@torch.inference_mode()
def check(t,stream):
    from chain import buffers
    seed=7710+t
    rng=random.Random(seed)
    layers=40
    data=buffers(t,stream,layers,seed)
    inp,_,_,_,buf,q,sx,ab,args,s,keep,_=data
    src=[*buf,q,sx,keep[2],ab]
    modes={-1:(launch,7)}
    modes.update({k:pair(k) for k in range(24)})
    def run(k):
        fn,mode=modes[k]
        for arg in args:fn(s,t,1,mode,arg)
    def reset():
        for x in src:
            if x.is_floating_point():x.fill_(float('nan'))
            else:x.fill_(-67)
    def validate(j):
        total=0
        for k,g in graphs.items():
            reset()
            g.replay()
            stream.synchronize()
            if k==-1:
                ref=[v.clone() for v in src]
                assert all(bool(torch.isfinite(v).all()) for v in ref)
            else:
                for col,(a,b) in enumerate(zip(ref,src)):
                    assert torch.equal(a,b),(t,k,j,col,int((a!=b).sum()))
                    total+=b.numel()
        print('pair checked',t,j,len(modes)-1,total,flush=True)
    graphs={}
    for k in modes:
        print('testing',t,k,flush=True)
        run(k)
        stream.synchronize()
        g=torch.npu.NPUGraph()
        with torch.npu.graph(g,stream=stream):run(k)
        graphs[k]=g
    keys=list(modes)
    times={k:[] for k in keys}
    for j in range(-4,32):
        inp[0].normal_()
        inp[1].normal_()
        if j in (-4,0,8,16,24,31):validate(j)
        rng.shuffle(keys)
        ev={}
        for k in keys:
            a,b=torch.npu.Event(enable_timing=True),torch.npu.Event(enable_timing=True)
            a.record()
            graphs[k].replay()
            b.record()
            ev[k]=a,b
        stream.synchronize()
        if j<0:continue
        for k,(a,b) in ev.items():times[k].append(round(a.elapsed_time(b)*1000/layers,5))
    for k,us in times.items():
        print(json.dumps(dict(mode=k,t=t,seed=seed,median=st.median(us),us=us)),flush=True)


if __name__=='__main__':
    import tprun
    tprun.load()
    s=torch.npu.Stream()
    s.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(s):
        for t in (6,5):check(t,s)
