"""Token-preserving mHC checks with independently sampled branch outputs.

Every path receives the same BF16 branch result x_i. The residual and all three
coefficient tensors are recurrent. This isolates mHC drift from sampling,
routing, quantization and projections in the rest of the model.
"""
import argparse
import json
import math
import torch

import mhc910 as m
from bench import inputs, capture


KEYS=('r','y','post','comb','pre')


def metrics(out, ref):
    result={}
    for name,a,b in zip(KEYS,out,ref,strict=True):
        x=a.detach().cpu().float().reshape(-1)
        y=b.detach().cpu().float().reshape(-1)
        assert x.shape==y.shape and bool(torch.isfinite(x).all() and torch.isfinite(y).all())
        df=x-y
        nx=torch.linalg.vector_norm(x.double()).item()
        ny=torch.linalg.vector_norm(y.double()).item()
        cos=(torch.dot(x.double(),y.double()).item()/(nx*ny) if nx and ny else float(nx==ny))
        result[name]=dict(maxabs=df.abs().max().item(),relative_l2=torch.linalg.vector_norm(df.double()).item()/max(ny,1e-20),
                          cosine=cos,exact=(x==y).float().mean().item())
    return result


def summary(records):
    return {name:{k:(min if k in ('cosine','exact') else max)(record[name][k] for record in records)
                  for k in ('maxabs','relative_l2','cosine','exact')} for name in KEYS}


def compact(d):
    return {k:{a:float('%.8g'%b) for a,b in v.items()} for k,v in d.items()}


def recurrent(t,steps):
    g=torch.Generator().manual_seed(1214+t)
    z=torch.randn(t,m.H,generator=g,dtype=torch.float32).bfloat16()
    w=m.make_dummy_weights('cpu',18+t)
    cpu=m.boot(z,*w)
    native=m.boot(z.npu(),*(v.npu() for v in w))
    fused=native
    nat_metrics=[]
    cpu_metrics=[]
    direct=[]
    for i in range(steps):
        x=torch.randn(t,m.H,generator=g,dtype=torch.float32).bfloat16()
        cpu_w=m.make_dummy_weights('cpu',seed=3100+t*100+i)
        npu_w=tuple(y.npu() for y in cpu_w)
        nx=x.npu()
        def args(x,a,w):
            r,_,post,comb,pre=a
            return x,r,pre,post,comb,*w
        cpu=m.native_mhc(*args(x,cpu,cpu_w))
        same=m.fused_mhc(*args(nx,native,npu_w))
        native=m.native_mhc(*args(nx,native,npu_w))
        fused=m.fused_mhc(*args(nx,fused,npu_w))
        direct.append(metrics(same,native))
        nat_metrics.append(metrics(fused,native))
        cpu_metrics.append(metrics(fused,cpu))
        if i+1 in {1,6,20,40,80,steps}:
            print(json.dumps(dict(tokens=t,step=i+1,kind='chained',vs_native=compact(nat_metrics[-1]),vs_cpu=compact(cpu_metrics[-1]))))
    print(json.dumps(dict(tokens=t,steps=steps,kind='worst',single_boundary_vs_native=compact(summary(direct)),
                          chained_vs_native=compact(summary(nat_metrics)),chained_vs_cpu=compact(summary(cpu_metrics)))))


def edge_cases(t):
    tests=['random','peaked','first','zeros','tiny']
    a=tuple(z.npu() for z in inputs(t,1))
    g,out=capture(lambda:m.fused_mhc(*a),1)
    for seed,mode in enumerate(tests):
        b=inputs(t,982+seed,mode)
        for dst,src in zip(a,b): dst.copy_(src)
        g.replay()
        torch.npu.synchronize()
        ref=m.native_mhc(*b)
        native=m.native_mhc(*a)
        d=metrics(out,ref)
        dn=metrics(out,native)
        print(json.dumps(dict(tokens=t,kind='graph_changed_input',mode=mode,vs_cpu=compact(d),vs_native=compact(dn))))
        for name in ('post','comb','pre'):
            assert d[name]['maxabs']<1e-4,(mode,name,d)
        for name in ('r','y'):
            assert d[name]['relative_l2']<1e-3,(mode,name,d)


@torch.inference_mode()
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--device',type=int,required=True)
    args=ap.parse_args()
    import torch_npu
    from vllm_ascend.utils import bootstrap_custom_op_env
    bootstrap_custom_op_env()
    torch.npu.set_device(args.device)
    m.initialize()
    for t,n in ((6,80),(5,6)):
        edge_cases(t)
        recurrent(t,n)


if __name__=='__main__': main()
