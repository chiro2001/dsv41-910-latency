"""TP8 1024x5120 BF16 projected output, strict K-axis summation order."""
from pathlib import Path
import ctypes as ct
import os,json,random,statistics as st

import torch
import torch_npu


def order():
    groups=torch.arange(20)
    first=groups//2-groups%2
    return (first[:,None]+(1-2*(groups%2))[:,None]*torch.arange(16))%16


def pack(w):
    assert w.is_contiguous() and w.shape==(1024,5120) and w.dtype==torch.bfloat16
    native=w.view(16,4,16,20,256).permute(3,0,1,4,2).contiguous().view(320,-1)
    indices=(order()+torch.arange(20)[:,None]*16).flatten().to(device=w.device)
    return native.index_select(0,indices).flatten()


class WoB:
    def __init__(self,stream,mode):
        assert mode in range(12) and os.environ['TASK_QUEUE_ENABLE']=='0'
        self.mode=mode
        self.stream=stream.npu_stream
        f=ct.CDLL(str(Path('libwob.so').resolve())).lx_wob_serve
        f.restype=None
        f.argtypes=[ct.c_void_p]*4+[ct.c_int,ct.c_int]
        self.fn=f

    def __call__(self,x,w):
        assert x.shape in ((6,1024),(5,1024)) and w.numel()==1024*5120
        assert x.device==w.device and x.dtype==w.dtype==torch.bfloat16
        assert x.is_contiguous() and w.is_contiguous()
        assert torch.npu.current_stream().npu_stream==self.stream
        y=x.new_empty((x.shape[0],5120))
        self.fn(self.stream,x.data_ptr(),w.data_ptr(),y.data_ptr(),x.shape[0],self.mode)
        return y


@torch.inference_mode()
def test(stream,t):
    seed=12514+t
    rng=random.Random(seed)
    torch.manual_seed(seed)
    layers=40
    ops={k:WoB(stream,k) for k in range(12)}
    weights=[(torch.randn(1024,5120,device='npu')/32).bfloat16() for _ in range(layers)]
    banks=[pack(w) for w in weights]
    x=torch.randn(layers,t,1024,device='npu',dtype=torch.bfloat16)
    def run(k):
        if k<0:return [v@w for v,w in zip(x,weights)]
        return [ops[k](v,w) for v,w in zip(x,banks)]
    graphs={}
    for k in (-1,*ops):
        out=run(k)
        val=torch.stack(out).cpu()
        if k==-1:ref=val
        else:
            diff=int((val!=ref).sum())
            print('WoB initial',t,k,diff,flush=True)
            assert diff==0
        g=torch.npu.NPUGraph()
        with torch.npu.graph(g,stream=stream):out=run(k)
        graphs[k]=g,out
    keys=list(graphs)
    times={k:[] for k in keys}
    total=0
    for j in range(-4,32):
        x.normal_(std=(1.,.03125,8.)[j%3])
        rng.shuffle(keys)
        ev={}
        for k in keys:
            a,b=torch.npu.Event(enable_timing=True),torch.npu.Event(enable_timing=True)
            a.record()
            graphs[k][0].replay()
            b.record()
            ev[k]=a,b
        stream.synchronize()
        if j<0:continue
        ref=torch.stack(graphs[-1][1])
        assert torch.isfinite(ref).all()
        for k,(a,b) in ev.items():
            times[k].append(round(a.elapsed_time(b)*1000/layers,5))
            if k<0:continue
            val=torch.stack(graphs[k][1])
            assert torch.equal(ref,val),(j,t,k,int((ref!=val).sum()))
            total+=ref.numel()
        if j in (0,8,16,31):print('WoB checked',t,j,len(ops),total,flush=True)
    for k,us in times.items():
        print(json.dumps(dict(t=t,mode=k,seed=seed,median=st.median(us),us=us)),flush=True)


if __name__=='__main__':
    import tprun
    tprun.load()
    s=torch.npu.Stream()
    s.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(s):
        for t in (6,5):test(s,t)
