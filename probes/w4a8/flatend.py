"""T6 identity-order expert dequantization and reduction on the AIV."""
import ctypes as ct
from pathlib import Path
import os,json,random,statistics as st

import numpy as np
import torch
import torch_npu
from mix import ptr
from epilogue import Restore


class End:
    def __init__(self,stream,index):
        assert os.environ['TASK_QUEUE_ENABLE']=='0' and index in range(24)
        self.stream=stream.npu_stream
        self.index=index
        self.mode=2  # Consume pre-dequantization FP16 components.
        self.fn=ct.CDLL(str(Path('libflatend.so').resolve())).lx_end
        self.fn.argtypes=[ct.c_void_p,ct.c_int,ct.POINTER(ct.c_void_p)]
        self.fn.restype=None

    def __call__(self,x,bias,scales,idx,ids,scores,shared):
        assert x.shape==(72,5120) and x.dtype==torch.float16
        assert ids.shape==scores.shape==(6,6) and ids.dtype==torch.int32
        assert bias.shape==(384,5120) and bias.dtype==scales.dtype==scores.dtype==torch.float32
        assert scales.numel()==36 and shared.shape==(6,5120) and shared.dtype==torch.bfloat16
        assert idx.numel()==36 and idx.dtype==torch.int32
        y=torch.empty_like(shared)
        args=(x,bias,scales,ids,scores,shared,y)
        assert all(a.is_contiguous() and a.device==x.device for a in args)
        self.fn(self.stream,self.index,ptr(*args))
        return y


@torch.inference_mode()
def check(stream):
    seed=8239
    torch.manual_seed(seed)
    rng=random.Random(seed)
    modes={-1:Restore(stream,2)}
    modes.update({i:End(stream,i) for i in range(24)})
    tags=torch.tensor(np.load('routes.npz')['target128'][:32].astype(np.int32),device='npu').view(32,40,6,6)
    assert tags.min()>=0 and tags.max()<384
    ids=tags[0].clone()
    idx=torch.arange(36,device='npu',dtype=torch.int32)
    raw=torch.randn(40,72,5120,device='npu',dtype=torch.float16)
    bias=torch.randn(40,384,5120,device='npu')
    scales=torch.rand(40,36,device='npu')
    scores=torch.rand(40,6,6,device='npu')
    shared=torch.randn(40,6,5120,device='npu',dtype=torch.bfloat16)
    def run(op):
        return [op(raw[j],bias[j],scales[j],idx,ids[j],scores[j],shared[j]) for j in range(40)]
    copies=3
    gs={}
    for k,op in modes.items():
        run(op)
        stream.synchronize()
        g=torch.npu.NPUGraph()
        with torch.npu.graph(g,stream=stream):
            for _ in range(copies):out=run(op)
        gs[k]=g,out
    keys=list(modes)
    data={k:[] for k in keys}
    total=0
    for j in range(-3,32):
        ids.copy_(tags[j])
        raw.normal_(std=(1.,.002,1024.)[j%3])
        if j%4==0:scores.normal_()
        else:scores.uniform_()
        rng.shuffle(keys)
        ev={}
        for k in keys:
            a,b=torch.npu.Event(enable_timing=True),torch.npu.Event(enable_timing=True)
            a.record()
            gs[k][0].replay()
            b.record()
            ev[k]=a,b
        stream.synchronize()
        if j<0:continue
        ref=torch.stack(gs[-1][1])
        assert torch.isfinite(ref).all()
        for k,(a,b) in ev.items():
            data[k].append(round(a.elapsed_time(b)*1000/(40*copies),5))
            if k==-1:continue
            assert torch.equal(ref,torch.stack(gs[k][1])),(k,j)
            total+=ref.numel()
        if j in (0,8,16,31):print('end checked',j,len(keys)-1,total,flush=True)
    for k,us in data.items():
        print(json.dumps(dict(mode=k,seed=seed,copies=copies,median=st.median(us),us=us)),flush=True)


if __name__=='__main__':
    import tprun
    tprun.load()
    s=torch.npu.Stream()
    s.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(s):check(s)
