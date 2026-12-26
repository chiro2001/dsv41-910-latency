"""Fuse W2 and its complete routed/shared epilogue. Only valid with local slots."""
import ctypes as ct
import os
from pathlib import Path
import torch
from mix import ptr


class Mixed:
    def __init__(self,stream,mode):
        assert os.environ.get('TASK_QUEUE_ENABLE')=='0' and mode in range(32)
        self.fn=ct.CDLL(str(Path('libtdmix.so').resolve())).tdmix
        self.fn.argtypes=[ct.c_void_p,ct.c_int,ct.POINTER(ct.c_void_p)]
        self.fn.restype=None
        self.stream=stream.npu_stream
        self.mode=mode
        self.width=640 if mode>=16 else 0

    def __call__(self,q,ids,bank,sm,idx,labels,scores,shared):
        w,sc,bias=bank
        assert q.shape==(36,320) and ids.shape==(36,) and sc.shape==(384,1,5120)
        assert w.shape==(384,320,640) and bias.shape==(384,5120)
        assert q.dtype==torch.int8 and ids.dtype==w.dtype==torch.int32 and sc.dtype==torch.int64
        assert labels.shape==scores.shape==(6,6) and ids.data_ptr()==labels.data_ptr()
        assert sm.shape==(36,) and shared.shape==(6,5120) and shared.dtype==torch.bfloat16
        assert scores.dtype==sm.dtype==bias.dtype==torch.float32
        raw=q.new_empty((72,5120),dtype=torch.float16)
        y=torch.empty_like(shared)
        args=(q,ids,w,sc,raw,bias,sm,scores,shared,y)
        assert all(v.is_contiguous() and v.device==q.device for v in args)
        self.fn(self.stream,self.mode,ptr(*args))
        return raw,y


@torch.inference_mode()
def check(stream):
    import p0,tprun
    from epilogue import Restore
    from flat import Flat
    import random,statistics as st,json
    import numpy as np
    seed=2356
    gen=torch.Generator(device='npu').manual_seed(seed)
    rng=random.Random(seed)
    tags=torch.tensor(np.load('routes.npz')['target128'][:32].astype(np.int32),device='npu').view(32,40,36)
    assert tags.min()>=0 and tags.max()<384
    buf=tags[0].clone()
    bits=torch.randint(-128,128,(40,36,320),dtype=torch.int8,device='npu',generator=gen)
    base=Flat(stream,0,0)
    ep=Restore(stream,2)
    scales=torch.rand(40,36,device='npu',generator=gen)*.04
    scores=torch.rand(40,6,6,device='npu',generator=gen)
    shared=torch.randn(40,6,5120,dtype=torch.bfloat16,device='npu',generator=gen)
    def reference(q,ids,bank,sm,idx,labels,scores,shared):
        w,sc,bias=bank
        raw=base(q,ids,w,sc,1024,4)
        return raw,ep(raw,bias,sm,idx,labels,scores,shared)
    modes={-1:reference}
    modes.update({i:Mixed(stream,i) for i in range(32)})
    banks=[]
    for j in range(3):
        w,sc,bias=tprun._w4(384,320,5120,'npu:0',gen)
        banks.append({0:(w,sc,bias),640:(p0.pack(w,640),sc,bias)})
    graphs={}
    def run(op):
        width=getattr(op,'width',0)
        return [op(bits[j],buf[j],banks[j%3][width],scales[j],base.idx,buf[j].view(6,6),scores[j],shared[j]) for j in range(40)]
    def snapshot(out):
        return [torch.stack(z).cpu() for z in zip(*out)]
    def compare(a,b,key):
        for j,(x,y) in enumerate(zip(a,b,strict=True)):
            assert torch.equal(x,y),(key,j,int((x!=y).sum()),x[0,0,:4],y[0,0,:4])
    for i,op in modes.items():
        print('testing mixed',i,flush=True)
        out=run(op)
        stream.synchronize()
        now=snapshot(out)
        if i==-1:ref=now
        compare(now,ref,i)
        graph=torch.npu.NPUGraph()
        with torch.npu.graph(graph,stream=stream):out=run(op)
        graphs[i]=(graph,out)
    order=list(graphs)
    times={k:[] for k in order}
    for j in range(-5,32):
        bits.copy_(torch.randint(-128,128,bits.shape,dtype=torch.int8,device='npu',generator=gen))
        buf.copy_(tags[j])
        shared.normal_()
        scores.uniform_()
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
            ref=snapshot(graphs[-1][1])
            assert all(torch.isfinite(y).all() for y in ref)
            for i in range(len(modes)-1):
                compare(snapshot(graphs[i][1]),ref,(j,i))
            print('mixed checked',j,len(modes)-1,sum(x.numel() for x in ref),flush=True)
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
