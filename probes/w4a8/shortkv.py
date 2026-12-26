"""Dense prefix with T6 positions in [1,159] and identity page mapping.

The caller binds a supported step outside graph capture. The TP8 runner
uses a fixed start of 126. Rebind before passing a different positions tensor.
"""
from pathlib import Path
import ctypes as ct
import os,random,json,statistics as st

import torch
import torch_npu
from mix import ptr


class Short:
    def __init__(self,stream,mode):
        assert os.environ.get('TASK_QUEUE_ENABLE')=='0' and mode in (0,1,2)
        self.fn=ct.CDLL(str(Path('libshortkv.so').resolve())).lx_shortkv
        self.fn.argtypes=[ct.c_void_p,ct.c_int,ct.c_int,ct.POINTER(ct.c_void_p)]
        self.fn.restype=None
        self.stream=stream.npu_stream
        if mode:
            import qkv
            qkv.initialize()
            self.lut=qkv._lut
        self.mode=mode
        buf=lambda width,dtype:torch.empty(6,2,8,width,dtype=dtype,device='npu')
        self.raw=buf(160,torch.float32)
        self.prob=buf(160,torch.bfloat16)
        self.pv=buf(512,torch.float32)

        self.bound=None

    def bind(self,positions):
        pos=positions.cpu()
        assert 1<=int(pos[0])<=154 and torch.equal(pos,pos[0]+torch.arange(6,dtype=torch.int32))
        self.bound=positions.data_ptr()

    def __call__(self,a,q,step):
        assert self.bound==step.positions.data_ptr()
        p,r=a.plan,a.ratio
        assert p.backend=='smla' and not p.full_indexer and not step.draft and r in (1,2)
        assert q.shape==(6,8,512) and q.dtype==a.swa.dtype==a.long.dtype==torch.bfloat16
        assert a.swa.shape==(512,512) and a.long.shape==(512//r,512)
        assert a.sink.shape==(8,) and a.sink.dtype==torch.float32
        assert step.positions.shape==(6,) and step.positions.dtype==torch.int32
        assert torch.npu.current_stream().npu_stream==self.stream
        y=torch.empty_like(q)
        args=(q,a.swa,a.long,a.sink,step.positions,self.raw,self.prob,self.pv,y)
        assert all(v.is_contiguous() and v.device==q.device for v in args)
        if self.mode:
            cs,_,neg=step.rope[True]
            assert all(v.is_contiguous() and v.device==q.device and v.dtype==torch.float32
                       and v.numel()==384 for v in (cs,neg))
            args=(*args,cs,neg,self.lut)
        else:args=(*args,q,q,q)
        self.fn(self.stream,r,self.mode,ptr(*args))
        return y


def detail(op,a,q,start,ref,out):
    v=out.cpu()
    z=ref.cpu()
    print('different',start,a.ratio,(v!=z).sum(-1).tolist(),'max',
          float((z.float()-v.float()).abs().max()),'finite',bool(torch.isfinite(v).all()),flush=True)
    print('values',z[0,0,:6].tolist(),v[0,0,:6].tolist())
    for i in range(2):
        end=start+1
        x=(a.swa[max(0,end-128):end] if not i else a.long[:end//a.ratio]).float().cpu()
        n=len(x)
        stride=(n+31)//32*32
        read=lambda v:v[0,i].cpu().reshape(-1)[:8*stride].view(8,stride).float()
        sk=read(op.raw)[:,:n]
        p=read(op.prob)
        orig=q[0].float().cpu()@x.T
        pv=op.pv[0,i].cpu()
        print('debug',i,n,'QK',float((sk-orig).abs().max()),'P',p[0,:4].tolist(),
              'tail',float(p[:,n:].abs().sum()),'PV',float((pv-p[:,:n]@x).abs().max()),flush=True)


@torch.inference_mode()
def check(stream,rotary=False):
    from attention.attention910 import AttentionPlan,Attention910
    seed=11249+int(rotary)
    rng=random.Random(seed)
    torch.manual_seed(seed)
    p=AttentionPlan('npu:0',tp=8,max_len=512,nz='kn')
    layers=[Attention910(p,i) for i in (2,20)]
    ops={i:Short(stream,i) for i in range(3 if rotary else 1)}
    def result(a,q,step,key):
        raw=a.attend(q,step) if key==-1 else ops[key](a,q,step)
        if rotary and key<=0:return p.rotary(raw,step.rope[True],inverse=True)
        return raw
    steps=[126,127,1,2,3,14,15,16,28,29,30,31,32,57,60,62,63,64,93,95,96,121,122,124,125,128,129,150,153,154]
    steps+=[rng.randint(1,154) for _ in range(64-len(steps))]
    q=torch.empty(6,8,512,dtype=torch.bfloat16,device='npu')
    count=0
    for j,start in enumerate(steps):
        step=p.prepare(p.offsets+start)
        for a in layers:
            a.swa.normal_()
            a.long.normal_()
            q.normal_(std=(1.,.2,3.,7.)[j%4])
            a.sink.uniform_(-6.,6.)
            ref=result(a,q,step,-1)
            for key,op in ops.items():
                if j<2:print('test short',key,start,a.ratio,flush=True)
                op.bind(step.positions)
                out=result(a,q,step,key)
                x,y=ref.cpu(),out.cpu()
                if not torch.equal(x,y):
                    detail(op,a,q,start,ref,out)
                    raise AssertionError((key,start,a.ratio))
                assert torch.isfinite(y).all()
                count+=x.numel()
        if j in (0,8,16,32,63):print('short checked',j,len(ops),count,flush=True)
    copies=32
    for a in layers:
        step=p.prepare(p.offsets+126)
        for op in ops.values():op.bind(step.positions)
        inputs=torch.randn(copies,6,8,512,dtype=torch.bfloat16,device='npu')
        def run(k):
            return [result(a,x,step,k) for x in inputs.unbind()]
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
            for k,(u,v) in ev.items():
                samples[k].append(round(u.elapsed_time(v)*1000/copies,5))
                assert torch.equal(ref,torch.stack(graphs[k][1]).cpu()),(k,j,a.ratio)
        for k,us in samples.items():
            print(json.dumps(dict(ratio=a.ratio,mode=k,seed=seed,median=st.median(us),us=us)),flush=True)


if __name__=='__main__':
    import tprun
    tprun.load()
    stream=torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):check(stream)
