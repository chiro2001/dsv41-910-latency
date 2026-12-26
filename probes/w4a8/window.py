"""BS1 dense sliding window for the two non-compressed main and three draft layers."""
import ctypes as ct
import json
import os
from pathlib import Path
import random
import statistics as st

import torch
import torch_npu
from mix import ptr


class Window:
    def __init__(self,stream,mode,t):
        assert os.environ.get('TASK_QUEUE_ENABLE')=='0' and mode in (0,2) and t in (5,6)
        self.fn=ct.CDLL(str(Path('libwindow.so').resolve())).lx_window_serve
        self.fn.argtypes=[ct.c_void_p,ct.c_int,ct.c_int,ct.POINTER(ct.c_void_p)]
        self.fn.restype=None
        self.stream=stream.npu_stream
        if mode:
            import qkv
            qkv.initialize()
            self.lut=qkv._lut
        self.mode,self.t=mode,t
        def buf(width,dtype):return torch.empty(t,2,8,width,dtype=dtype,device='npu')
        self.raw=buf(160,torch.float32)
        self.prob=buf(160,torch.bfloat16)
        self.pv=buf(512,torch.float32)
        self.bound=None

    def bind(self,positions):
        pos=positions.cpu()
        assert 0<=int(pos[0])<=512-self.t and torch.equal(pos,pos[0]+torch.arange(self.t,dtype=torch.int32))
        self.bound=positions.data_ptr()

    def __call__(self,a,q,step):
        t=self.t
        assert self.bound==step.positions.data_ptr()
        assert a.plan.backend=='smla' and a.ratio==0 and a.draft==step.draft==(t==5)
        assert q.shape==(t,8,512) and q.dtype==a.swa.dtype==torch.bfloat16
        assert a.swa.shape==(512,512) and a.sink.shape==(8,) and a.sink.dtype==torch.float32
        assert step.positions.shape==(t,) and step.positions.dtype==torch.int32
        assert torch.npu.current_stream().npu_stream==self.stream
        y=torch.empty_like(q)
        args=(q,a.swa,a.sink,step.positions,self.raw,self.prob,self.pv,y)
        assert all(v.is_contiguous() and v.device==q.device for v in args)
        if self.mode:
            cs,_,neg=step.rope[False]
            assert all(v.is_contiguous() and v.device==q.device and v.dtype==torch.float32
                       and v.numel()==t*64 for v in (cs,neg))
            args=(*args,cs,neg,self.lut)
        else:args=(*args,q,q,q)
        self.fn(self.stream,t,self.mode,ptr(*args))
        return y


@torch.inference_mode()
def check(stream,t):
    from attention.attention910 import AttentionPlan,Attention910
    seed=19615+t
    rng=random.Random(seed)
    torch.manual_seed(seed)
    p=AttentionPlan('npu:0',tp=8,max_len=512,nz='kn')
    a=Attention910(p,0 if t==6 else 40)
    ops={i:Window(stream,i,t) for i in (0,2)}
    def prepare(start):
        step=p.prepare(p.offsets[:t]+start,draft=t==5)
        for op in ops.values():op.bind(step.positions)
        return step
    def result(q,step,key):
        raw=a.attend(q,step) if key==-1 else ops[key](a,q,step)
        if key<=0:return p.rotary(raw,step.rope[False],inverse=True)
        return raw
    starts=[126,127,0,1,2,3,12,13,14,15,16,27,28,29,30,31,32,57,60,62,63,64,93,95,96,
            120,121,122,123,124,125,128,129,150,153,154,250,251,255,256,378,380,384,512-t]
    starts+=[rng.randint(0,512-t) for _ in range(96-len(starts))]
    q=torch.empty(t,8,512,dtype=torch.bfloat16,device='npu')
    count=0
    for j,start in enumerate(starts):
        step=prepare(start)
        a.swa.normal_()
        q.normal_(std=(1.,.2,3.,7.)[j%4])
        a.sink.uniform_(-6.,6.)
        ref=result(q,step,-1).cpu()
        assert torch.isfinite(ref).all()
        for key in ops:
            out=result(q,step,key).cpu()
            if not torch.equal(out,ref):
                print('window mismatches',t,key,j,start,int((out!=ref).sum()),
                      float((out.float()-ref.float()).abs().max()),(out!=ref).sum((1,2)).tolist(),flush=True)
                raise AssertionError('window')
            count+=ref.numel()
        if j in (0,7,16,32,63,95):print('window checked',t,j,count,flush=True)
    copies=32
    step=prepare(126)
    inputs=torch.randn(copies,t,8,512,dtype=torch.bfloat16,device='npu')
    def run(k):return [result(x,step,k) for x in inputs.unbind()]
    samples={k:[] for k in (-1,*ops)}
    graphs={}
    for k in samples:
        run(k)
        stream.synchronize()
        g=torch.npu.NPUGraph()
        with torch.npu.graph(g,stream=stream):out=run(k)
        graphs[k]=g,out
    keys=list(samples)
    for j in range(-5,32):
        inputs.normal_()
        a.swa.normal_()
        rng.shuffle(keys)
        ev={}
        for k in keys:
            u,v=torch.npu.Event(enable_timing=True),torch.npu.Event(enable_timing=True)
            u.record()
            graphs[k][0].replay()
            v.record()
            ev[k]=u,v
        stream.synchronize()
        if j<0:continue
        ref=torch.stack(graphs[-1][1]).cpu()
        assert torch.isfinite(ref).all()
        for k,(u,v) in ev.items():
            samples[k].append(round(u.elapsed_time(v)*1000/copies,5))
            assert torch.equal(ref,torch.stack(graphs[k][1]).cpu()),(k,j,t)
    for k,us in samples.items():
        print(json.dumps(dict(t=t,mode=k,seed=seed,median=st.median(us),us=us)),flush=True)


if __name__=='__main__':
    import tprun
    tprun.load()
    stream=torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        for t in (6,5):check(stream,t)
