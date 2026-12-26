"""A3 W2 variants. Each core works on a fixed token and 1280 output channels."""
import ctypes as ct
import json
import os
from pathlib import Path
import random
import statistics as st

import numpy as np
import torch
import torch_npu


class Down:
    def __init__(self,stream,mode):
        assert os.environ.get('TASK_QUEUE_ENABLE')=='0' and mode in range(32)
        self.fn=ct.CDLL(str(Path('libtoken_down.so').resolve())).tokdown
        self.fn.argtypes=[ct.c_void_p]*6+[ct.c_int]
        self.fn.restype=None
        self.stream=stream.npu_stream
        self.mode=mode
        self.width=(320 if mode>=28 else 640) if mode>=16 else 0

    def __call__(self,q,ids,w,sc):
        assert q.shape==(36,320) and ids.shape==(36,) and sc.shape==(384,1,5120)
        assert w.shape==(384,320,640)
        assert q.dtype==torch.int8 and ids.dtype==w.dtype==torch.int32 and sc.dtype==torch.int64
        assert all(v.is_contiguous() and v.device==q.device for v in (q,ids,w,sc))
        y=q.new_empty((72,5120),dtype=torch.float16)
        self.fn(self.stream,*(z.data_ptr() for z in (q,ids,w,sc,y)),self.mode)
        return y


@torch.inference_mode()
def check(stream):
    import p0
    from flat import Flat
    import tprun
    seed=2627
    gen=torch.Generator(device='npu').manual_seed(seed)
    rng=random.Random(seed)
    tags=torch.tensor(np.load('routes.npz')['target128'][:32].astype(np.int32),device='npu').view(32,40,36)
    assert tags.min()>=0 and tags.max()<384
    buf=tags[0].clone()
    bits=torch.randint(-128,128,(40,36,320),dtype=torch.int8,device='npu',generator=gen)
    base=Flat(stream,0,0)
    modes={-1:lambda q,idx,w,sc:base(q,idx,w,sc,1024,4)}
    modes.update({i:Down(stream,i) for i in range(32)})
    banks=[]
    for j in range(3):
        w,sc,_=tprun._w4(384,320,5120,'npu:0',gen)
        banks.append(({0:w,640:p0.pack(w,640),320:p0.pack(w,320)},sc))
    graphs={}
    def run(op):
        width=getattr(op,'width',0)
        return [op(bits[j],buf[j],banks[j%3][0][width],banks[j%3][1]) for j in range(40)]
    for i,op in modes.items():
        print('testing down',i,flush=True)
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
        bits.copy_(torch.randint(-128,128,bits.shape,dtype=torch.int8,device='npu',generator=gen))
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
        if j in (0,16,31):
            ref=torch.stack(graphs[-1][1]).cpu()
            assert torch.isfinite(ref).all()
            for i in range(len(modes)-1):
                y=torch.stack(graphs[i][1]).cpu()
                assert torch.equal(y,ref),(j,i,int((ref!=y).sum()))
            print('down checked',j,len(modes)-1,ref.numel(),flush=True)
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
