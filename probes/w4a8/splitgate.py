"""T6 router quantizer. Partition each row among 1-3 AIVs after RMSNorm."""
import ctypes as ct
import json
import random
import statistics as st
from pathlib import Path

import torch
import torch_npu
from mix import ptr


class Split:
    def __init__(self,stream,mode):
        import os
        assert os.environ['TASK_QUEUE_ENABLE']=='0' and 0<=mode<12
        self.fn=ct.CDLL(str(Path('libsplitgate.so').resolve())).launch_split
        self.fn.argtypes=[ct.c_void_p,ct.c_int,ct.c_int,ct.POINTER(ct.c_void_p),ct.c_int]
        self.fn.restype=None
        self.stream=stream.npu_stream
        self.mode=mode

    def __call__(self,g,x,r,pre,post,comb):
        assert g.n==6 and g.width==384
        bits=x.new_empty((6,5120),dtype=torch.int8)
        sx=x.new_empty(6,dtype=torch.float32)
        a=ptr(x,r,pre,post,comb,*g.w,*g.out,g.tmp,g.p,g.logits,bits,sx)
        self.fn(self.stream,6,384,a,self.mode)
        return (*g.out,g.logits),bits,sx


@torch.inference_mode()
def check(stream):
    from gate8 import BoundGate
    from flat import Flat
    from mix import m
    layers=40
    seed=1893
    torch.manual_seed(seed)
    rng=random.Random(seed)
    ops={-1:Flat(stream,0,0).gate}
    for i in range(12):ops[i]=Split(stream,i)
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
        rows=[(*ff,bb,ss) for ff,bb,ss in graphs[i][1]]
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
        print('split checked',j,checks,sorted(failed),flush=True)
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
