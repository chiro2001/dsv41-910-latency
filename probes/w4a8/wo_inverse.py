"""One-shot TP8 inverse rotation + Wo_A, including the original BF16 round."""
import ctypes as ct
import os
from pathlib import Path
import statistics as st
import json
import random

import torch
import torch_npu
import qkv


class Inverse:
    def __init__(self,stream,mode):
        assert os.environ.get('TASK_QUEUE_ENABLE')=='0' and 0<=mode<12
        self.fn=ct.CDLL(str(Path('libinverse.so').resolve())).inverse_wo
        self.fn.argtypes=[ct.c_void_p]*7+[ct.c_int]*2
        self.fn.restype=None
        self.stream=stream.npu_stream
        self.mode=mode
        qkv.initialize()

    def __call__(self,op,x,rope):
        cos,nsin=rope[0],rope[2]
        t=op.t
        assert t in (5,6) and x.numel()==t*4096 and x.dtype==op.b.dtype==torch.bfloat16
        assert op.b.numel()==4096*1024 and op.k==4096
        assert cos.numel()==nsin.numel()==t*64 and cos.dtype==nsin.dtype==torch.float32
        y=x.new_empty((t,1024))
        args=(x,op.b,cos,nsin,qkv._lut,y)
        assert all(a.device==x.device and a.is_contiguous() for a in args)
        self.fn(self.stream,*(a.data_ptr() for a in args),t,self.mode)
        return y


@torch.inference_mode()
def check(t,stream):
    from attention.attention910 import _enable_custom_ops
    from wo8 import Projection
    _enable_custom_ops()
    seed=3872+t
    torch.manual_seed(seed)
    layers=40
    ops=[Projection(stream,(torch.randn((1,4096,1024),device='npu')/64).bfloat16(),t,'c')
         for _ in range(layers)]
    variants=[Inverse(stream,i) for i in range(12)]
    phase=torch.randn(t,32,device='npu').repeat_interleave(2,-1).view(t,1,1,64)
    rope=(phase.cos(),phase.sin(),-phase.sin())
    def run(i,rows):
        out=[]
        for op,x in zip(ops,rows):
            if i==-1:
                torch.ops._C_ascend.inplace_partial_rotary_mul(
                    x.view(t,1,8,512),rope[0],rope[2],'interleave',[448,512])
                y=op(x)
            else:y=variants[i](op,x,rope)
            out.append(y)
        return out
    graphs={}
    x=torch.randn(layers,t,8,512,device='npu').bfloat16()
    for i in range(-1,len(variants)):
        print('testing inverse',t,i,flush=True)
        src=x.clone()
        tmp=run(i,src)
        stream.synchronize()
        if i==-1:ref=torch.stack(tmp).cpu();rot=src.cpu()
        else:
            assert torch.equal(rot,src.cpu()),(t,i,'rotate')
            out=torch.stack(tmp).cpu()
            assert torch.equal(out,ref),(t,i,int((ref!=out).sum()))
        graph=torch.npu.NPUGraph()
        with torch.npu.graph(graph,stream=stream):out=run(i,src)
        graphs[i]=graph,src,out
    rng=random.Random(seed)
    order=list(graphs)
    times={k:[] for k in order}
    for j in range(-5,32):
        x.normal_()
        phase.copy_(torch.randn(t,32,device='npu').repeat_interleave(2,-1).view(t,1,1,64))
        rope[0].copy_(phase.cos())
        rope[2].copy_(-phase.sin())
        for g,src,out in graphs.values():src.copy_(x)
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
            ref=torch.stack(graphs[-1][2]).cpu()
            rot=graphs[-1][1].cpu()
            assert torch.isfinite(ref).all()
            for i in range(len(variants)):
                y=torch.stack(graphs[i][2]).cpu()
                assert torch.equal(graphs[i][1].cpu(),rot),(j,i,'rotate')
                assert torch.equal(y,ref),(j,i,int((ref!=y).sum()))
            print('inverse checked',t,j,len(variants),ref.numel(),rot.numel(),flush=True)
        if j>=0:
            for i,(a,b) in events.items():times[i].append(round(a.elapsed_time(b)*1000/layers,5))
    for k,us in times.items():
        print(json.dumps(dict(t=t,mode=k,seed=seed,median=st.median(us),us=us)),flush=True)


if __name__=='__main__':
    import tprun
    tprun.load()
    s=torch.npu.Stream()
    s.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(s):
        for t in (6,5):check(t,s)
