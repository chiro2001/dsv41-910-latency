"""FFN boundary plus gate. Only for TASK_QUEUE_ENABLE=0, one device, static shapes."""
import ctypes as c
import os,torch,torch_npu as n
from mix import ptr,Path,fast,rand,m
from statistics import median
import json,random

class BoundGate:
    def __init__(self,stream,w,proj,t):
        assert os.environ['TASK_QUEUE_ENABLE']=='0'
        self.fn=c.CDLL(str(Path('libgate.so').resolve())).launch_gate
        self.fn.argtypes=[c.c_void_p,c.c_int,c.c_int,c.POINTER(c.c_void_p)]
        self.fn.restype=None
        self.stream=stream.npu_stream
        self.n=t
        self.width=proj.size(1)
        assert self.width==(384 if t==6 else 128)
        self.w=w
        self.p=proj.T.contiguous().view(-1,32,320,16).transpose(1,2).contiguous()
        def alloc(*shape,dtype=torch.float):return torch.empty(shape,dtype=dtype,device='npu')
        self.out=(alloc(t,4,5120,dtype=torch.bfloat16),alloc(t,5120,dtype=torch.bfloat16),
                  alloc(t,4),alloc(t,4,4),alloc(t,4))
        self.tmp=alloc(t*(20480+20*32)+20*256)
        self.logits=alloc(t,self.width)
    def __call__(self,x,r,pre,post,comb):
        a=ptr(x,r,pre,post,comb,*self.w,*self.out,self.tmp,self.p,self.logits)
        self.fn(self.stream,self.n,self.width,a)
        return *self.out,self.logits

@torch.inference_mode()
def test(t,stream,seed):
    torch.manual_seed(seed)
    count=40
    h=5120
    e=384 if t==6 else 128
    x,r=rand(count,t,h),rand(count,t,4,h)
    pre,post,comb=torch.rand(count,t,4).npu(),torch.rand(count,t,4).npu(),torch.randn(count,t,4,4).softmax(-1).npu()
    W=[m.make_dummy_weights('npu:0',seed+ii) for ii in range(count)]
    gate=[(torch.randn(e,h)/h**.5).bfloat16().npu().T for _ in range(count)]
    ops=[BoundGate(stream,w,p,t) for w,p in zip(W,gate)]
    def run(mode):
        out=[]
        for i in range(count):
            inp=x[i],r[i],pre[i],post[i],comb[i]
            if mode==0:
                a=fast.fused_mhc(*inp,*W[i])
                y=(*a,torch.mm(a[1],gate[i],out_dtype=torch.float32))
            else:y=ops[i](*inp)
            out.append(y)
        return out
    graphs=[]
    for mode in range(2):
        stream.synchronize()
        run(mode)
        stream.synchronize()
        g=torch.npu.NPUGraph()
        with torch.npu.graph(g,stream=stream):out=run(mode)
        graphs.append((g,out))
    changes=0
    err=0.
    for _ in range(4):
        x.copy_(rand(*x.shape))
        for g,_ in graphs:g.replay()
        stream.synchronize()
        for col in range(6):
            a,b=[torch.stack([z[col] for z in out]).cpu() for _,out in graphs]
            assert torch.isfinite(b).all()
            if col!=5:assert torch.equal(a,b),(t,col,(a!=b).sum())
            else:
                changes+=int((a!=b).sum())
                err=max(err,float((a-b).abs().max()))
    timing=[[],[]]
    for j in range(-5,31):
        for i in [j%2,1-j%2]:
            a,b=torch.npu.Event(enable_timing=True),torch.npu.Event(enable_timing=True)
            a.record()
            for _ in range(4):graphs[i][0].replay()
            b.record()
            b.synchronize()
            if j>=0:timing[i].append(round(a.elapsed_time(b)*1000/(count*4),4))
    print(json.dumps(dict(t=t,seed=seed,changed=changes,maxerr=err,numel=t*e*count*4,
                          p50=[median(ts) for ts in timing],us=timing)),flush=True)

if __name__=='__main__':
    torch.npu.set_device(0)
    torch.ops.load_library(str(Path('../../mhc/exact/build/mhc910_fast.so').resolve()))
    stream=torch.npu.Stream()
    with torch.npu.stream(stream):
        for t in (6,5):test(t,stream,4585+t)
