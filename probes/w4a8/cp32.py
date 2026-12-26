"""Short-context C2 projection. Match PyTorch's FP32 reference before timing."""
from pathlib import Path
import ctypes as ct
import json,os,random,statistics as st

import torch
import torch_npu


def tile_order():
    # After group 19 the final 64 columns use forward accumulation.
    j=torch.arange(20)
    first=3*(j//2)-(j%2)
    return (first[:,None]+(1-2*(j%2))[:,None]*torch.arange(40))%40


def pack(w):
    assert w.shape==(5120,1024) and w.dtype==torch.float32
    wt=w.t().contiguous()
    main=wt[:960].view(20,48,40,128).transpose(1,2).contiguous().view(800,48*128)
    ids=(tile_order()+40*torch.arange(20)[:,None]).flatten().to(device=w.device)
    main=main.index_select(0,ids).view(20,40,48,16,8).transpose(2,3)
    tail=wt[960:].view(2,32,640,8).transpose(1,2)
    return torch.cat([v.contiguous().view(-1) for v in (main,tail)])


class CP32:
    def __init__(self,stream,mode):
        assert os.environ.get('TASK_QUEUE_ENABLE')=='0' and 0<=mode<10
        self.fn=ct.CDLL(str(Path('libcp32.so').resolve())).lx_cp32
        self.fn.argtypes=[ct.c_void_p]*4+[ct.c_int]
        self.fn.restype=None
        self.stream=stream.npu_stream
        self.mode=mode

    def __call__(self,x,w):
        assert x.shape==(6,5120) and w.numel()==5120*1024
        assert x.is_contiguous() and w.is_contiguous() and w.device==x.device
        assert x.dtype==w.dtype==torch.float32
        assert torch.npu.current_stream().npu_stream==self.stream
        y=x.new_empty(6,1024)
        self.fn(self.stream,x.data_ptr(),w.data_ptr(),y.data_ptr(),self.mode)
        return y


@torch.inference_mode()
def check(stream):
    seed=4541
    torch.manual_seed(seed)
    rng=random.Random(seed)
    weights=[(torch.randn(1024,5120,device='npu')/5120**.5).t() for _ in range(3)]
    banks=[pack(w) for w in weights]
    ops={i:CP32(stream,i) for i in range(10)}
    x=torch.randn(3,6,5120,device='npu').bfloat16()
    gs={}
    def run(i):
        if i==-1:return [v.float()@w for v,w in zip(x,weights)]
        return [ops[i](v.float(),w) for v,w in zip(x,banks)]
    copies=12
    for i in [-1,*ops]:
        print('testing cp32',i,flush=True)
        out=run(i)
        stream.synchronize()
        val=torch.stack(out).cpu()
        if i==-1:ref=val
        print('initial',i,int((ref!=val).sum()),float((ref-val).abs().max()),float((ref-val).norm()/ref.norm()),flush=True)
        g=torch.npu.NPUGraph()
        with torch.npu.graph(g,stream=stream):
            for _ in range(copies):out=run(i)
        gs[i]=g,out
    order=list(gs)
    samples={k:[] for k in gs}
    diffs={k:[0,0.,0] for k in gs}
    for j in range(-4,64):
        x.normal_()
        rng.shuffle(order)
        events={}
        for i in order:
            a,b=torch.npu.Event(enable_timing=True),torch.npu.Event(enable_timing=True)
            a.record()
            for _ in range(3):gs[i][0].replay()
            b.record()
            events[i]=a,b
        stream.synchronize()
        if j>=0:
            ref=torch.stack(gs[-1][1]).cpu()
            for k,(a,b) in events.items():
                y=torch.stack(gs[k][1]).cpu()
                assert torch.isfinite(y).all()
                diffs[k][0]+=int((ref!=y).sum())
                diffs[k][1]=max(diffs[k][1],float((ref-y).abs().max()))
                diffs[k][2]+=y.numel()
                samples[k].append(round(a.elapsed_time(b)*1000/(9*copies),5))
    for k,us in samples.items():
        print(json.dumps(dict(mode=k,seed=seed,copies=copies,diffs=diffs[k],median=st.median(us),us=us)),flush=True)
    assert any(diffs[k][0]==0 for k in ops)


if __name__=='__main__':
    import tprun
    tprun.load()
    s=torch.npu.Stream()
    s.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(s):check(s)
