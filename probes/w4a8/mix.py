"""A3 mHC loop + Qa/KV overlap, isolated graph benchmark with exact checks."""
import ctypes as c
import json, sys, random, statistics as st
from pathlib import Path
import torch
import torch_npu
from mhc import mhc910 as m
from mhc.exact import fast

H=5120
P=c.c_void_p
launch=c.CDLL(str(Path('libroll.so').resolve())).roll
launch.argtypes=[P,c.c_int,c.c_int,c.c_int,c.POINTER(P)]
launch.restype=None

def ptr(*args):
    return (P*len(args))(*(a.data_ptr() for a in args))

def rand(*shape):
    return torch.randn(shape).bfloat16().npu()

@torch.inference_mode()
def test(n,stream,samples,reps,seed):
    torch.manual_seed(seed+n)
    x,r=rand(n,H),rand(n,4,H)
    pre,post,comb=[v.npu() for v in (torch.randn(n,4).sigmoid(),torch.randn(n,4).sigmoid()*2,torch.randn(n,4,4).softmax(-1))]
    weights=[torch.stack(z).npu() for z in zip(*(m.make_dummy_weights('cpu',seed+3*j) for j in range(2*reps)))]
    bcpu=torch.randint(-127,128,(reps,19,96,H),dtype=torch.int8)
    b=bcpu.view(reps,19,96,160,32).transpose(2,3).contiguous().npu()
    def alloc(*shape,dtype=torch.float):
        return torch.empty(shape,dtype=dtype,device='npu')
    buf=[alloc(2,n,4,H,dtype=torch.bfloat16),alloc(2,n,H,dtype=torch.bfloat16),
         alloc(2,n,4),alloc(2,n,4,4),alloc(2,n,4)]
    tmp=alloc(n*(20480+20*32)+20*256)
    q,sx,out=alloc(n,H,dtype=torch.int8),alloc(n),alloc(n,1792,dtype=torch.int32)
    ab=alloc(n,1792,dtype=torch.bfloat16)
    ws=(torch.rand(reps,1792)*.0002+.0001).bfloat16().npu()
    nz=[torch_npu.npu_format_cast(u.reshape(-1,H)[:1792].T.contiguous().npu(),29) for u in bcpu]
    rows=[]
    for j in range(reps):
        args=[]
        inp=(x,r,pre,post,comb)
        for i in range(2):
            nr,y,np,nc,na=dest=[d[i] for d in buf]
            args.append(ptr(*inp,*(w[j*2+i] for w in weights),*dest,tmp,q,sx,b[j],out,ws[j],ab))
            inp=(y,nr,na,np,nc)
        rows.append(args)
    s=stream.npu_stream
    cases={'split2':[(0,1,0),(1,1,0)], 'loop2':[(0,2,0)], 'ahead2':[(0,2,6)],
           'qsplit':[(0,1,1),(0,1,2)],'qserial':[(0,1,3)],'qoverlap':[(0,1,4)],'qearly':[(0,1,5)]}
    cases.update(qbf16=[(0,1,7)])
    def baseline(pair):
        for j in range(reps):
            inp=(x,r,pre,post,comb)
            for i in range(2 if pair else 1):
                nr,y,np,nc,na=fast.fused_mhc(*inp,*(w[2*j+i] for w in weights))
                inp=(y,nr,na,np,nc)
            if not pair:
                iq,sq=torch_npu.npu_dynamic_quant(y)
                fp=torch_npu.npu_quant_matmul(iq,nz[j],ws[j],pertoken_scale=sq,output_dtype=torch.bfloat16)
        if not pair: return iq,sq,fp
        return nr,y,np,nc,na
    def run(name):
        if name in ("fast2","native_bf16"):return baseline(name=="fast2")
        for args in rows:
            for i,rounds,mode in cases[name]:
                launch(s,n,rounds,mode,args[i])
    def validate(names):
        inp=(x,r,pre,post,comb)
        expected=[]
        for i in range(2):
            nr,y,np,nc,na=fast.fused_mhc(*inp,*(w[2*(reps-1)+i] for w in weights))
            expected.append([t.cpu() for t in (nr,y,np,nc,na)])
            inp=(y,nr,na,np,nc)

        iq,sq,fp=[v.cpu() for v in baseline(False)]
        sc=sq
        qi=iq
        gold=(qi.float()@bcpu[-1].reshape(-1,H)[:1792].float().T).int()
        for name,call in names.items():
            for d in [*buf,q,sx,out,ab]: d.zero_()
            stream.synchronize()
            call()
            stream.synchronize()
            for j in range(1 if name.startswith("q") else 2):
                for i,d in enumerate(buf):
                    got=d[j].cpu()
                    ref=expected[j][i]
                    assert torch.equal(got,ref),(name,j,i,(got!=ref).sum().item(),(got-ref).abs().max().item())
            if name.startswith('q'):
                actual=q.cpu()
                assert torch.equal(actual,qi),(name,'q',int((actual!=qi).sum()),(actual.float()-qi).abs().max())
                assert torch.equal(sx.cpu(),sc)
                got=out.cpu()
                assert torch.equal(got,gold),(name,"qkv",int((got!=gold).sum()),got[0,:5],gold[0,:5])
            if name=="qbf16":
                print("native diff q,scale,ab",int((iq!=actual).sum()),int((sq!=sx.cpu()).sum()),int((ab.cpu()!=fp).sum()),flush=True)
                if not torch.equal(ab.cpu(),fp):
                    a=gold.float()
                    w=ws[-1].cpu().float()
                    z=sc[:,None]
                    for d in [a*(z*w),a*z*w,a*w*z]:
                        print("diff BF16",int((d.bfloat16()!=fp).sum()))
                assert torch.equal(actual,iq) and torch.equal(ab.cpu(),fp)
            print("checked",n,name,flush=True)
    stream.synchronize()
    validate({name:lambda k=name:run(k) for name in cases})
    graphs={}
    for name in [*cases,"fast2","native_bf16"]:
        run(name)
        stream.synchronize()
        graph=torch.npu.NPUGraph()
        with torch.npu.graph(graph,stream=stream):
            run(name)
        graphs[name]=graph
    x.copy_(rand(n,H))
    r.copy_(rand(n,4,H))
    validate({k:g.replay for k,g in graphs.items() if k in cases})
    rng=random.Random(seed+n)
    times={k:[] for k in graphs}
    for i in range(samples+6):
        order=list(graphs)
        rng.shuffle(order)
        events={}
        for k in order:
            a,d=torch.npu.Event(enable_timing=True),torch.npu.Event(enable_timing=True)
            a.record()
            for _ in range(4):graphs[k].replay()
            d.record()
            events[k]=(a,d)
        stream.synchronize()
        if i>=6:
            for k,(a,d) in events.items():times[k].append(round(1000*a.elapsed_time(d)/(reps*4),4))
    for k,v in times.items():
        print(json.dumps(dict(tokens=n,method=k,seed=seed,reps=reps,p50=st.median(v),p90=sorted(v)[int(.9*samples)],us=v)),flush=True)
if __name__=='__main__':
    torch.npu.set_device(0)
    torch.npu.config.allow_internal_format=True
    torch.ops.load_library(str(Path('../../mhc/exact/build/mhc910_fast.so').resolve()))
    stream=torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        for n in [6,5]:
            test(n,stream,*map(int,sys.argv[1:]))
