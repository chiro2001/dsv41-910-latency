"""Numerics and graph replay benchmark. Default mode does not use an NPU."""
import argparse
import json
import statistics
import time

import torch
import mhc910 as m


def inputs(t, seed, mode='random'):
    gen = torch.Generator(device='cpu').manual_seed(seed)
    def rand(*shape): return torch.randn(*shape, generator=gen, dtype=torch.float32)
    w = m.make_dummy_weights("cpu",seed)
    r = rand(t,4,m.H).bfloat16()
    x = rand(t,m.H).bfloat16()
    pre = (rand(t,4) * .35).sigmoid()
    post = (rand(t,4) * .5).sigmoid() * 2
    comb = rand(t,4,4).softmax(-1)
    if mode == "zeros":
        x.zero_()
        r.zero_()
    if mode == "peaked":
        w[2][8:].mul_(5.0)
    if mode == "tiny":
        x.mul_(1e-10)
        r.mul_(1e-10)
    if mode == "first":
        r,pre = m.initial_residual(rand(t,m.H).bfloat16())
    return x,r,pre,post,comb,*w


def compare(label, got, ref, *, names=('r','y','post','comb','pre'), strict=True):
    mtr = {}
    ok = True
    for key, a, b in zip(names,got,ref,strict=True):
        a=a.cpu().float()
        b=b.cpu().float()
        assert a.shape == b.shape, (a.shape,b.shape)
        delta = (a-b).abs()
        tol = .004 if key in ('r','y') else .0001
        good = delta <= torch.maximum(a.abs(),b.abs()).clamp_min(1) * tol
        rate = float(good.float().mean())
        mtr[key]=[round(float(delta.max()),9),round(float(delta.square().mean().sqrt()),9),
                  round(rate,7),round(float((a==b).float().mean()),7)]
        ok = ok and bool(a.isfinite().all()) and rate >= (.98 if key in ('r','y') else .995)
    print(json.dumps(dict(test=label,ok=ok,metrics=mtr)))
    if strict and not ok:
        raise AssertionError(label)
    return ok


def capture(fn,repeats):
    for _ in range(4): fn()
    torch.npu.synchronize()
    graph=torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        for _ in range(repeats): out=fn()
    graph.replay()
    torch.npu.synchronize()
    return graph,out


def perf(label,fn,repeats,batches,iters):
    graph,out=capture(fn,repeats)
    vals=[]
    for _ in range(batches):
        a,b=torch.npu.Event(enable_timing=True),torch.npu.Event(enable_timing=True)
        a.record()
        for _ in range(iters): graph.replay()
        b.record(); b.synchronize()
        vals.append(a.elapsed_time(b)*1000/(iters*repeats))
    print(json.dumps(dict(bench=label,median_us=round(statistics.median(vals),3),
                          min_us=round(min(vals),3),max_us=round(max(vals),3))))


def test_device(t,args):
    print("T",t,flush=True)
    cpu=inputs(t,100+t)
    a=tuple(z.npu() for z in cpu)
    x,r,pre,post,comb,p,s,b,g=a
    expected=m.native_mhc(*cpu)
    ref=m.native_mhc(*a)
    compare("native/cpu",ref,expected,strict=args.strict)
    if args.native_only:
        perf("native",lambda:m.native_mhc(*a),args.unroll,args.batches,args.iters)
        return
    checks={
       "postcollapse": (lambda:m.tail(*a[:5]),lambda base:m.tail(*base[:5])),
       "tail": (lambda:m.tail(*a[:5],g),lambda base:m.native_mhc(*base)[:2]),
       "split": (lambda:m.split_mhc(*a),lambda base:m.native_mhc(*base)),
       "fused": (lambda:m.fused_mhc(*a),lambda base:m.native_mhc(*base)),
    }
    for tag,(fn,get_ref) in checks.items():
        if args.only and tag!=args.only: continue
        print("testing",tag,flush=True)
        baseline=get_ref(cpu)
        out=fn()
        compare(tag+"/cpu",out,baseline,names=('r','y','post','comb','pre')[:len(out)],strict=args.strict)
        compare(tag+"/native",out,ref[:len(out)],names=('r','y','post','comb','pre')[:len(out)],strict=args.strict) if tag!='postcollapse' else None
        if args.eager_only: continue
        graph,out=capture(fn,1)
        for mode in args.modes.split(','):
            changed=inputs(t,120+t,mode)
            for dst,src in zip(a,changed): dst.copy_(src)
            graph.replay()
            torch.npu.synchronize()
            compare(tag+"/graph/"+mode,out,get_ref(changed),names=('r','y','post','comb','pre')[:len(out)],strict=args.strict)
        for dst,src in zip(a,cpu): dst.copy_(src)
    if args.eager_only: return
    nr=m._post(x,r,post,comb)
    runners={
        "post": lambda:m._post(x,r,post,comb),
        "pre3": lambda:m._pre(nr,p,s,b,pre,m.NORM_EPS,m.HC_EPS,m.ITERS),
        "norm": lambda:m._norm(x,g,m.NORM_EPS),
        "native": lambda:m.native_mhc(*a),
        **{k:entry[0] for k,entry in checks.items()},
    }
    for tag,fn in runners.items():
        if args.only and tag not in (args.only,"native"): continue
        perf(tag,fn,args.unroll,args.batches,args.iters)


@torch.inference_mode()
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--device',type=int,default=None)
    ap.add_argument('--tokens',default='6,5')
    ap.add_argument('--modes',default='random,peaked,first,zeros,tiny')
    ap.add_argument('--unroll',type=int,default=100)
    ap.add_argument('--batches',type=int,default=7)
    ap.add_argument('--iters',type=int,default=20)
    ap.add_argument('--native-only',action='store_true')
    ap.add_argument('--eager-only',action='store_true')
    ap.add_argument('--strict',action='store_true')
    ap.add_argument('--only',default=None)
    args=ap.parse_args()
    if args.device is not None:
        import torch_npu
        from vllm_ascend.utils import bootstrap_custom_op_env
        bootstrap_custom_op_env()
        torch.npu.set_device(args.device)
        print("device",torch.npu.get_device_name(args.device),torch.npu.get_device_properties(args.device))
        m.initialize(custom=not args.native_only)
    for t in map(int,args.tokens.split(',')):
        if args.device is not None:
            test_device(t,args)
        else:
            a=inputs(t,42)
            ref=m.native_mhc(*a)
            out=m.tail(*a[:5],a[-1])
            compare("cpu/shifted",out,ref[:2],names=('r','y'))
            y=m.boot(a[0],*a[5:])[1]
            assert torch.equal(y,m._norm(a[0],a[-1],m.NORM_EPS))
            assert torch.allclose(ref[3].sum(-2),torch.ones_like(ref[2]),atol=1e-5)
    print("completed")


if __name__=='__main__':
    main()
