"""Validate TP8 Wo_A and Wo_B against the exact projection paths in stack.py."""
import os, ctypes as c, random, sys, json
import statistics as st
from pathlib import Path
import torch,torch_npu as n

def compiled(mode):
    f=getattr(c.CDLL(str(Path('libwo8'+mode+'.so').resolve())),'lx_wo8'+mode+'_launch')
    f.argtypes=[c.c_void_p]*4+[c.c_uint32]
    f.restype=None
    return f

def pack(w,k=4096):
    if k==4096: parts=[(0,16,48),(768,8,32)]
    else:parts=[(0,8,224),(1792,16,208)]
    assert w.is_contiguous() and w.dtype==torch.bfloat16 and w.shape[-2]==k
    return torch.cat([w[...,i:i+m*b].view(k//16,16,m,b).permute(2,0,3,1).contiguous().view(-1) for i,m,b in parts])

class Projection:
    def __init__(self,stream,w,t,mode):
        self.k,self.n=w.shape[-2:]
        self.stream=stream.npu_stream
        self.launch=compiled(mode)
        self.b=pack(w,self.k)
        self.out=w.new_empty((t,self.n))
        self.t=t
    def __call__(self,x):
        assert x.is_contiguous() and x.numel()==self.t*self.k and x.dtype==torch.bfloat16
        self.launch(self.stream,x.data_ptr(),self.b.data_ptr(),self.out.data_ptr(),self.t)
        return self.out

def stock_a(x,w):
    return n.npu_transpose_batchmatmul(x.view(-1,1,4096),w,perm_x1=(1,0,2),perm_x2=(0,1,2),perm_y=(1,0,2)).view(-1,1024)

@torch.inference_mode()
def test(stream,k,t,seed,layers=40):
    torch.manual_seed(seed+t)
    d=1024 if k==4096 else 5120
    def rnd(*s):return torch.randn(*s,device='npu').bfloat16()
    x=rnd(layers,t,k)
    w=[(rnd(1,d,k)*k**-.5).transpose(-1,-2).contiguous().view((1,k,d) if k==4096 else (k,d)) for _ in range(layers)]
    modes=['a','c'] if k==4096 else ['b']
    ops={m:[Projection(stream,u,t,m) for u in w] for m in modes}
    if k==4096:
        for m in ('mm','tbmm_nz','bmm','bmm_t','nz'):
            ops[m]=[(n.npu_format_cast(u,29) if m=='tbmm_nz' else (u.transpose(-1,-2).contiguous().transpose(-1,-2) if m=='bmm_t' else n.npu_format_cast(u[0].T.contiguous(),29).T if m=='nz' else u)) for u in w]
    def run(mode):
        if mode=='ref':return [(stock_a(v,u) if k==4096 else v@u) for v,u in zip(x,w)]
        if mode=='mm':return [v@u[0] for v,u in zip(x,w)]
        if mode=='nz':return [v@u for v,u in zip(x,ops[mode])]
        if mode=='tbmm_nz':return [stock_a(v,u) for v,u in zip(x,ops[mode])]
        if mode.startswith('bmm'):return [torch.bmm(v[None],u)[0] for v,u in zip(x,ops[mode])]
        return [o(v) for v,o in zip(x,ops[mode])]
    stream.synchronize()
    gs,outputs={},{}
    for m in ['ref',*ops]:
        run(m)
        stream.synchronize()
        graph=torch.npu.NPUGraph()
        with torch.npu.graph(graph,stream=stream):outputs[m]=run(m)
        gs[m]=graph
    stats={m:[0,0,0.,0.] for m in gs}
    for i in range(5):
        x.copy_(rnd(*x.shape))
        for g in gs.values():g.replay()
        stream.synchronize()
        ref=torch.stack(outputs['ref']).cpu().float()
        for m,o in outputs.items():
            a=torch.stack(o).cpu().float()
            assert torch.isfinite(a).all()
            s=stats[m]
            s[0]+=int((a!=ref).sum())
            s[1]+=a.numel()
            s[2]=max(s[2],float((a-ref).abs().max()))
            s[3]=max(s[3],float((a-ref).norm()/ref.norm()))
    order=list(gs)
    rng=random.Random(seed)
    times={m:[] for m in gs}
    for j in range(-4,27):
        rng.shuffle(order)
        ev={}
        for m in order:
            a,b=torch.npu.Event(enable_timing=True),torch.npu.Event(enable_timing=True)
            a.record()
            for _ in range(3):gs[m].replay()
            b.record()
            ev[m]=a,b
        stream.synchronize()
        if j>=0:
            for m,(a,b) in ev.items():times[m].append(round(a.elapsed_time(b)*1000/(3*layers),4))
    for m,us in times.items():
        print(json.dumps(dict(t=t,k=k,mode=m,seed=seed,stats=stats[m],median=st.median(us),us=us)),flush=True)
if __name__=='__main__':
    assert os.environ['TASK_QUEUE_ENABLE']=='0'
    torch.npu.set_device(0)
    torch.npu.config.allow_internal_format=True
    stream=torch.npu.Stream()
    with torch.npu.stream(stream):
        for t in (6,5):
            for k in (4096,1024):test(stream,k,t,3955)
