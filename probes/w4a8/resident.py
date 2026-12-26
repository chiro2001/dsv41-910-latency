"""Test and select TP8 W1 with one token pinned to a group of four cores."""
import ctypes as ct
import json
import os
from pathlib import Path
import random
import statistics as st

import numpy as np
import torch
import torch_npu

from flat import Flat

class Resident:
    def __init__(self,stream,mode):
        assert os.environ.get('TASK_QUEUE_ENABLE')=='0' and mode in range(24)
        self.fn=ct.CDLL(str(Path('libresident.so').resolve())).resident
        self.fn.argtypes=[ct.c_void_p]*6+[ct.c_int]
        self.fn.restype=None
        self.stream=stream.npu_stream
        self.mode=mode

    def __call__(self,q,ids,w,sc):
        assert q.shape==(6,5120) and ids.shape==(36,) and sc.shape==(384,1,640)
        assert w.shape in ((384,5120,72),(384,5120,80))
        assert q.dtype==torch.int8 and ids.dtype==w.dtype==torch.int32 and sc.dtype==torch.int64
        assert all(v.is_contiguous() and v.device==q.device for v in (q,ids,w,sc))
        y=q.new_empty((72,576),dtype=torch.float16)
        self.fn(self.stream,*(z.data_ptr() for z in (q,ids,w,sc,y)),self.mode)
        return y


@torch.inference_mode()
def check(stream):
    from s4mm import pack
    import narrow
    seed=2625
    gen=torch.Generator(device='npu').manual_seed(seed)
    rng=random.Random(seed)
    tags=torch.tensor(np.load('routes.npz')['target128'][:32].astype(np.int32),device='npu').view(32,40,36)
    assert tags.min()>=0 and tags.max()<384
    buf=tags[0].clone()
    bits=torch.randint(-128,128,(40,6,5120),dtype=torch.int8,device='npu',generator=gen)
    base=Flat(stream,0,0)
    modes={-1:lambda q,idx,w,sc:base(q,idx,w,sc,320,2)}
    modes.update({i:Resident(stream,i) for i in range(24)})
    banks=[]
    for j in range(3):
        w,sc,_=narrow._w4(384,5120,640,'npu:0',gen)
        banks.append((pack(w,144),sc))
        del w
    graphs={}
    def run(op):
        return [op(bits[j],buf[j],*banks[j%3]) for j in range(40)]
    for i,op in modes.items():
        print('testing resident',i,flush=True)
        out=run(op)
        stream.synchronize()
        now=torch.stack(out).cpu()
        if i==-1:ref=now
        assert torch.equal(now,ref),(i,int((now!=ref).sum()),now[0,0,:6],ref[0,0,:6])
        graph=torch.npu.NPUGraph()
        with torch.npu.graph(graph,stream=stream):out=run(op)
        graphs[i]=(graph,out)
    order=list(graphs)
    times={k:[] for k in order}
    for j in range(-5,32):
        bits.copy_(torch.randint(-128,128,bits.shape,dtype=torch.int8,device="npu",generator=gen))
        buf.copy_(tags[j])
        rng.shuffle(order)
        events={}
        for i in order:
            a,b=torch.npu.Event(enable_timing=True),torch.npu.Event(enable_timing=True)
            a.record()
            graphs[i][0].replay()
            b.record()
            events[i]=a,b
        stream.synchronize()
        if j in (0,8,16,24,31):
            ref=torch.stack(graphs[-1][1]).cpu()
            assert torch.isfinite(ref).all()
            for i in range(len(modes)-1):
                y=torch.stack(graphs[i][1]).cpu()
                assert torch.equal(y,ref),(j,i,int((ref!=y).sum()))
            print('resident checked',j,len(modes)-1,ref.numel(),flush=True)
        if j>=0:
            for i,(a,b) in events.items():times[i].append(round(a.elapsed_time(b),6))
    for k,v in times.items():
        print(json.dumps(dict(mode=k,seed=seed,avg=st.mean(v),p95=sorted(v)[30],ms=v)),flush=True)


if __name__=='__main__':
    import tprun
    tprun.load()
    s=torch.npu.Stream()
    s.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(s):check(s)
