"""T6 paired quantizers for shared W8 and routed W4 experts."""
import ctypes as ct
import json
import random
import statistics as st
from pathlib import Path

import torch
import torch_npu
from mix import ptr


class Dual:
    def __init__(self,stream,mode):
        import os
        assert os.environ['TASK_QUEUE_ENABLE']=='0' and mode in range(6)
        self.fn=ct.CDLL(str(Path('libdualgate.so').resolve())).dual_gate
        self.fn.argtypes=[ct.c_void_p,ct.POINTER(ct.c_void_p),ct.c_int]
        self.fn.restype=None
        self.stream=stream.npu_stream
        self.mode=mode

    def __call__(self,g,x,r,pre,post,comb):
        assert g.n==6 and g.width==384
        bits=x.new_empty((6,5120),dtype=torch.int8)
        sx=x.new_empty(6,dtype=torch.float32)
        sq=torch.empty_like(bits)
        ss=torch.empty_like(sx)
        args=ptr(x,r,pre,post,comb,*g.w,*g.out,g.tmp,g.p,g.logits,bits,sx,sq,ss)
        self.fn(self.stream,args,self.mode)
        return (*g.out,g.logits),bits,sx,sq,ss


@torch.inference_mode()
def check(stream):
    from gate8 import BoundGate
    from splitgate import Split
    from mix import m
    layers=40
    seed=3680
    torch.manual_seed(seed)
    rng=random.Random(seed)
    single=Split(stream,0)
    def reference(*args):
        ff,bits,sx=single(*args)
        return ff,bits,sx,*torch_npu.npu_dynamic_quant(ff[1])
    ops={-1:reference}
    for i in range(6):ops[i]=Dual(stream,i)
    x=torch.randn(layers,6,5120,device='npu').bfloat16()
    r=torch.randn(layers,6,4,5120,device='npu').bfloat16()
    pre,post=[torch.rand(layers,6,4).npu() for _ in range(2)]
    comb=torch.randn(layers,6,4,4).softmax(-1).npu()
    inputs=list(zip(x,r,pre,post,comb))
    gates=[BoundGate(stream,m.make_dummy_weights('npu:0',seed+j),
                     (torch.randn(384,5120)/5120**.5).bfloat16().npu().T,6) for j in range(layers)]
    def run(op):
        return [op(g,*args) for g,args in zip(gates,inputs)]
    graphs={}
    def snapshot(i):
        graphs[i][0].replay()
        stream.synchronize()
        rows=[(*ff,*parts) for ff,*parts in graphs[i][1]]
        return [torch.stack(a).cpu() for a in zip(*rows)]
    checks=0
    failed=set()
    def verify(j):
        nonlocal checks
        base=snapshot(-1)
        assert all(torch.isfinite(z).all() for z in base)
        for i in list(graphs)[1:]:
            if i in failed:continue
            got=snapshot(i)
            for k,(a,b) in enumerate(zip(got,base,strict=True)):
                if not torch.equal(a,b):
                    z=tuple(torch.nonzero(a!=b)[0].tolist())
                    print('mismatch',j,i,k,int((a!=b).sum()),z,a[z].item(),b[z].item(),flush=True)
                    failed.add(i)
                checks+=a.numel()
        print('dual checked',j,checks,sorted(failed),flush=True)
    for i,op in ops.items():
        print("checking mode",i,flush=True)
        run(op)
        stream.synchronize()
        graph=torch.npu.NPUGraph()
        with torch.npu.graph(graph,stream=stream):out=run(op)
        graphs[i]=(graph,out)
    verify(-1)
    order=[k for k in graphs if k not in failed]
    times={i:[] for i in order}
    for j in range(-4,32):
        x.normal_()
        r.normal_()
        rng.shuffle(order)
        events={}
        for i in order:
            a,b=torch.npu.Event(enable_timing=True),torch.npu.Event(enable_timing=True)
            a.record()
            for _ in range(3):graphs[i][0].replay()
            b.record()
            events[i]=a,b
        stream.synchronize()
        if j>=0:
            for i,(a,b) in events.items():times[i].append(round(a.elapsed_time(b)*1000/(3*layers),5))
        if j in (0,8,16,24,31):verify(j)
    for i in sorted(times):
        if i not in failed:
            us=times[i]
            print(json.dumps(dict(mode=i,seed=seed,layers=layers,median=st.median(us),us=us)),flush=True)
    assert not failed,failed


if __name__=='__main__':
    import tprun
    tprun.load()
    stream=torch.npu.Stream()
    with torch.npu.stream(stream):
        check(stream)
