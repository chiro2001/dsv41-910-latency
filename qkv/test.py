"""Compare stock ACLNN with BS1 A3 QA/WKV epilogue on irregular page layouts."""
import argparse
import json
import statistics
import torch
import torch_npu as n
import qkv
from moe.fast_moe import load_custom


def random_inputs(t,i):
    dev='npu'
    def values(*shape):
        scale=(1e-7,1e-4,1.,1e3,1e-11)[i%5]
        return (torch.randn(*shape)*scale).bfloat16().to(dev)
    ab=values(t,1792)
    if i%23==4:ab[0].zero_()
    q=values(1280)
    kv=values(512)
    if i%3==2:q.fill_(1);kv.fill_(1)
    phi=torch.randn(t,32).repeat_interleave(2,dim=1).view(t,1,1,64)
    cs=torch.cat([phi.cos(),phi.sin()],dim=-1).to(dev)
    cos,sin=cs.chunk(2,dim=-1) if i%2 else (phi.cos().to(dev),phi.sin().to(dev))
    entries=[[1,126],[1,127],[0,0],[0,1],[0,2],[0,3]][:t]
    if i%3==0:entries[-1]=[-1,-1]
    if i%3==1:entries[0]=[2,0]
    if i%3==2:entries[1]=[0,128]
    xy=torch.tensor(entries,dtype=torch.int32 if i%2 else torch.int64,device=dev)
    if i%2:xy=torch.cat((xy,xy),dim=1)[:,:2]
    shape=(2,128 if i%2 else 131,1,512)
    page=torch.full(shape,-29,dtype=torch.bfloat16,device=dev)
    return ab,q,kv,cos,sin,page,xy,entries


def reference(ab,q,kv,c,s,page,xy,entries):
    a,b=ab.split((1280,512),dim=-1)
    z,rs=n.npu_rms_norm(a.contiguous(),q,1e-20)
    qi,scales=n.npu_dynamic_quant(z)
    h,ks=n.npu_rms_norm(b.contiguous(),kv,1e-20)
    h=h.view(-1,1,1,512)
    torch.ops._C_ascend.inplace_partial_rotary_mul(h,c.contiguous(),s.contiguous(),
                           rotary_mode='interleave',partial_slice=[448,512])
    ref=page.clone()
    for j,(p,k) in enumerate(entries):
        if 0<=p<2 and 0<=k<128:ref[p,k]=h[j,0]
    return z,qi,scales,ref


def verify(t,ncases,modes):
    stat={m:[0,0,0,0] for m in modes}
    for i in range(ncases):
        data=random_inputs(t,i)
        *args,cache,xy,entries=data
        gold=[x.cpu() for x in reference(*data)]
        for m in modes:
            trial=cache.clone()
            out=qkv.run(*args,trial[:,:128],xy,m)
            if m&24==24:out=(out[0],*n.npu_dynamic_quant(out[0]))
            for j,(a,b) in enumerate(zip(gold,(*out,trial))):
                if j==0 and m&32:continue
                b=b.cpu()
                diff=(a!=b)
                if diff.any():
                    if not stat[m][j] and m in (0,1,8,16):
                        print('first',i,t,m,j,int(diff.sum()),a[diff][:4].tolist(),b[diff][:4].tolist())
                    stat[m][j]+=int(diff.sum())
    print(json.dumps(dict(t=t,cases=ncases,fields=['qr','int8','scales','pages'],mismatch=stat)))
    return [m for m,x in stat.items() if sum(x)==0]


def capture(fn,depth):
    s=torch.npu.Stream()
    s.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(s):
        for _ in range(5):out=fn()
    s.synchronize()
    g=torch.npu.NPUGraph()
    with torch.npu.graph(g,stream=s):
        for _ in range(depth):out=fn()
    g.replay()
    torch.npu.synchronize()
    return g,out


def bench(t,modes):
    *args,cache,xy,entries=random_inputs(t,3)
    # Include actual cache stores in every case.
    depth=43
    fns={}
    for m in modes:
        def fn(mode=m):
            y=qkv.run(*args,cache,xy,mode)
            if (mode&24)==24:return n.npu_dynamic_quant(y[0])
            return y
        fns[str(m)]=fn
    graphs={k:capture(f,depth) for k,f in fns.items()}
    values={k:[] for k in fns}
    for rep in range(13):
        for k in list(graphs)[::(1 if rep%2 else -1)]:
            g,_=graphs[k]
            a,b=torch.npu.Event(enable_timing=True),torch.npu.Event(enable_timing=True)
            g.replay()
            a.record()
            for _ in range(12):g.replay()
            b.record()
            b.synchronize()
            if rep>=2:values[k].append(a.elapsed_time(b)*1e3/(depth*12))
    print(json.dumps(dict(t=t,us={k:statistics.median(v) for k,v in values.items()})))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--cases',default=4,type=int)
    p.add_argument('--modes',default='0,1,2,4,8,9,16,17,24,25')
    p.add_argument('--bench',action='store_true')
    a=p.parse_args()
    with torch.inference_mode():
        torch.npu.set_device(0)
        torch.npu.config.allow_internal_format=True
        torch.manual_seed(123)
        load_custom()
        qkv.initialize()
        m=list(map(int,a.modes.split(',')))
        valid=set(m)
        for t in (5,6):
            valid &= set(verify(t,a.cases,m))
            if a.bench:bench(t,m)
        print('passing',sorted(valid))
