"""Compare eager and captured A3 mHC variants against matching native inputs."""
import argparse
from collections import defaultdict
import json
import torch
from . import debug_outputs, launch, fused_mhc, initialize
from .. import mhc910 as m
from bench import inputs, capture, perf

NAMES=('r','y','post','comb','pre','collapse','rstd')


def native(a):
    x,r,pre,post,comb,w,s,b,g=a
    r=m._post(x,r,post,comb)
    raw,np,nc,na=m._pre(r,w,s,b,pre,m.NORM_EPS,m.HC_EPS,m.ITERS)
    y,rstd=torch.ops.npu.npu_rms_norm(raw,g,m.NORM_EPS)
    return tuple(x.cpu() for x in (r,y,np,nc,na,raw,rstd.reshape(-1)))


def sample(t,i):
    kind=('random','peaked','first','zeros','tiny')[i] if i<5 else 'random'
    a=inputs(t,t*10003+13*i,kind)
    if i>=5:
        if i%3==0:
            # Larger logits exercise saturation and nearly sparse rows.
            a[6].mul_(5)
            a[7][8:].mul_(2)
        elif i%3==1:
            a[1].mul_(10.**((i%7)-3))
            a[0].mul_(10.**((i%5)-2))
    return a


class Stats:
    def __init__(self):
        self.bad=defaultdict(int)
        self.count=defaultdict(int)
        self.peak=defaultdict(float)
        self.first={}
        self.calls=0

    def update(self,value,ref,tag):
        self.calls+=1
        for key,x,y in zip(NAMES,value,ref):
            x=x.detach().cpu().contiguous()
            y=y.detach().cpu().contiguous()
            assert x.shape==y.shape and x.dtype==y.dtype, (key,x.shape,y.shape,x.dtype,y.dtype)
            assert x.isfinite().all() and y.isfinite().all(), (key,tag)
            typ=torch.int16 if x.dtype==torch.bfloat16 else torch.int32
            count=int((x.view(typ)!=y.view(typ)).sum())
            self.bad[key]+=count
            self.count[key]+=x.numel()
            if count:
                self.peak[key]=max(self.peak[key],float((x.float()-y.float()).abs().max()))
                self.first.setdefault(key,tag)

    def report(self,t,mode,kind):
        print(json.dumps(dict(t=t,mode=mode,kind=kind,calls=self.calls,
                             changed=dict(self.bad),elements=dict(self.count),peak=dict(self.peak),
                             first=self.first)),flush=True)
        return sum(self.bad.values())==0


def compare(t,mode,a,samples):
    fn=lambda:launch(*a,mode=mode|32)
    diagnostics=Stats()
    plain=Stats()
    for dst,src in zip(a,samples[0][0]): dst.copy_(src)
    diagnostics.update(debug_outputs(fn()),samples[0][1],'eager')
    graph,out=capture(fn,1)
    normal,prod=capture(lambda:fused_mhc(*a,mode=mode),1)
    for i,(cpu,ref) in enumerate(samples):
        for dst,src in zip(a,cpu): dst.copy_(src)
        graph.replay()
        normal.replay()
        torch.npu.synchronize()
        diagnostics.update(debug_outputs(out),ref,i)
        plain.update(prod,ref[:5],i)
    exact=diagnostics.report(t,mode,'eager_and_diagnostic_graph')
    return plain.report(t,mode,'production_graph') and exact


def recurrent(t,mode,steps):
    g=torch.Generator().manual_seed(1791+t)
    x=torch.randn(t,m.H,generator=g).bfloat16().npu()
    ref=m.boot(x,*m.make_dummy_weights(seed=3077+t))
    actual=ref
    stats=Stats()
    for i in range(steps):
        x=torch.randn(t,m.H,generator=g).bfloat16().npu()
        w=m.make_dummy_weights(seed=3100+100*t+i)
        def args(state):
            r,_,post,comb,pre=state
            return x,r,pre,post,comb,*w
        ref=m.native_mhc(*args(ref))
        actual=fused_mhc(*args(actual),mode=mode)
        stats.update(actual,ref,i+1)
    return stats.report(t,mode,'recurrent')


def ints(s): return tuple(map(int,s.split(','))) if s else ()


@torch.inference_mode()
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--tokens',type=ints,default=(6,5))
    ap.add_argument('--modes',type=ints,default=(1,9,25))
    ap.add_argument('--bench',type=ints,default=(1,9))
    ap.add_argument('--seeds',type=int,default=12)
    ap.add_argument('--chain',type=ints,default=())
    ap.add_argument('--strict',type=ints,default=())
    ap.add_argument('--steps',type=int,default=0)
    ap.add_argument('--batches',type=int,default=7)
    args=ap.parse_args()
    if args.modes and args.seeds<1:
        ap.error('Choose at least one input for correctness checks')
    if any(k<0 or k>=256 or k&32 for k in (*args.modes,*args.bench,*args.chain)):
        ap.error('Mode must be below 256, nonnegative, and have diagnostic bit 5 clear')
    import torch_npu
    torch.npu.set_device(0)
    torch.set_num_threads(1)
    initialize()
    print('probe',torch.npu.get_device_name(0),flush=True)
    failed=[]
    for t in args.tokens:
        a=tuple(z.npu() for z in sample(t,0))
        samples=[]
        for i in range(args.seeds if args.modes else 0):
            cpu=sample(t,i)
            samples.append((cpu,native(tuple(z.npu() for z in cpu))))
        for mode in args.modes:
            if not compare(t,mode,a,samples) and mode in args.strict:
                failed.append((t,mode,'graph'))
        for mode in args.chain:
            if not recurrent(t,mode,args.steps or (80 if t==6 else 6)) and mode in args.strict:
                failed.append((t,mode,'chain'))
        if args.bench:
            for dst,src in zip(a,sample(t,0)): dst.copy_(src)
            runs=[('native',lambda:m.native_mhc(*a)),('old',lambda:m.fused_mhc(*a))]
            runs.extend((str(k),lambda k=k:fused_mhc(*a,mode=k)) for k in args.bench)
            for tag,fn in runs:
                perf(f'T{t}/{tag}',fn,80,args.batches,15)
    if failed:
        raise AssertionError(failed)


if __name__=='__main__':
    main()
