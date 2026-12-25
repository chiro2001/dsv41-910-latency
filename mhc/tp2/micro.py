"""Explicit two-worker probe, installed last in LX_PATCH on the dummy runner.

Uses the already initialized TP device group. Does not create, destroy or own
communicators, expose addresses, or change model weights and RNG state.
"""
import json
import statistics
import torch
import torch.distributed as dist
from . import existing_group, initialize, collect, reduce_and_mhc
from .. import mhc910 as m
from ..exact.fast import initialize as initialize_fast, fused_mhc

_installed=False


def _emit(**values):
    print("LX_TP2_MICRO "+json.dumps(values,sort_keys=True),flush=True)


def _capture(fn,n):
    for _ in range(3): fn()
    torch.npu.synchronize()
    graph=torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        for _ in range(n): result=fn()
    graph.replay()
    torch.npu.synchronize()
    return graph,result


def _timing(g,n,iters):
    start,end=torch.npu.Event(enable_timing=True),torch.npu.Event(enable_timing=True)
    start.record()
    for _ in range(iters): g.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end)*1000/(n*iters)


def _diff(x,y):
    a=x.detach().cpu().contiguous()
    b=y.detach().cpu().contiguous()
    if a.shape!=b.shape or a.dtype!=b.dtype:
        raise ValueError((a.shape,b.shape,a.dtype,b.dtype))
    typ=torch.int16 if a.dtype==torch.bfloat16 else torch.int32
    return int((a.view(typ)!=b.view(typ)).sum()),float((a.float()-b.float()).abs().max())


def _x(t,rank,seed):
    gen=torch.Generator().manual_seed(713+seed)
    x=torch.randn(t,m.H,generator=gen).bfloat16()
    if seed==0:
        vals=([1.,1.0078125,-1.,-1.0078125] if rank==0 else [1/256,1/256,-1/256,-1/256])
        x.copy_(torch.tensor(vals).repeat(t,m.H//4))
    elif seed==1:
        if rank: x.neg_()
    else:
        if rank: x=torch.randn(t,m.H,generator=gen).bfloat16()
        if seed==2: x.mul_(1e-20)
        if seed==3: x.mul_(1e-5 if rank else 10.)
    return x


def _find_wo(model):
    for a in model.modules():
        if (hasattr(a,'v41_impl') and hasattr(a,'wo_b') and hasattr(a,'dsa_attn')
            and tuple(a.wo_b.weight.shape)==(5120,4096) and a.wo_b.weight.dtype==torch.bfloat16
            and a.wo_b.tp_size==2 and a.wo_b.reduce_results and a.wo_b.custom_op is None
            and getattr(a.dsa_attn.dsa_attn.impl,'_lx_wo_bound',False)):
            return a.wo_b
    return None


def _case(t,pg,b,rank,unroll):
    device=b.weight.device
    gen=torch.Generator().manual_seed(9813+t)
    def rand(*shape):
        return torch.randn(*shape,generator=gen,dtype=torch.float32)
    state=(rand(t,4,m.H).bfloat16(),rand(t,4).sigmoid(),2*rand(t,4).sigmoid(),
           rand(t,4,4).softmax(-1),*m.make_dummy_weights('cpu',t+611))
    state=tuple(a.to(device) for a in state)
    x=_x(t,rank,5).to(device)
    z=rand(t,4096).bfloat16().to(device)
    y=torch.empty_like(x)
    zero=torch.zeros_like(x)
    def inplace(a):
        dist.all_reduce(a,group=pg)
        return a
    def ar_copy():
        y.copy_(x)
        return inplace(y)
    def ag_mhc():
        return reduce_and_mhc(x,*state,pg=pg)
    def ar_mhc():
        return fused_mhc(ar_copy(),*state)
    def project():
        return b.quant_method.apply(b,z,bias=None)
    def baseline():
        local=project()
        y.copy_(inplace(local.clone()))
        return fused_mhc(y,*state)
    def copy():
        y.copy_(project())
        return fused_mhc(inplace(y),*state)
    def direct():
        torch.mm(z,b.weight.t(),out=y)
        return fused_mhc(inplace(y),*state)
    def gather():
        return reduce_and_mhc(project(),*state,pg=pg)
    def gather_out():
        torch.mm(z,b.weight.t(),out=y)
        return reduce_and_mhc(y,*state,pg=pg)
    # No control flow depends on rank-local tensor values.
    report={}
    def observe(tag,got,ref):
        if not isinstance(got,tuple): got=(got,)
        if not isinstance(ref,tuple): ref=(ref,)
        keys={1:('value',),5:('r','y','post','comb','pre'),6:('r','y','post','comb','pre','sum')}[len(got)]
        for name,a,expected in zip(keys,got,ref,strict=True):
            changes,maximum=_diff(a,expected)
            row=report.setdefault(tag,dict(changed={},peak={}))
            row['changed'][name]=row['changed'].get(name,0)+changes
            if changes: row['peak'][name]=max(maximum,row['peak'].get(name,0.))
    diagnostic,out=_capture(lambda:reduce_and_mhc(x,*state,pg=pg,diagnostic=True),1)
    for seed in range(10):
        x.copy_(_x(t,rank,seed))
        ref_x=inplace(x.clone())
        ref=(*fused_mhc(ref_x,*state),ref_x)
        observe('ag_eager',reduce_and_mhc(x,*state,pg=pg,diagnostic=True),ref)
        diagnostic.replay()
        torch.npu.synchronize()
        observe('ag_replay',out,ref)
    funcs={'ar_only_zero':lambda:inplace(zero),'ar_copy':ar_copy,'ag_only':lambda:collect(x,pg),
           'ar_mhc':ar_mhc,'ag_mhc':ag_mhc,'wo_native':baseline,'wo_copy':copy,
           'wo_direct':direct,'wo_ag':gather,'wo_ag_out':gather_out}
    graphs={name:_capture(fn,unroll) for name,fn in funcs.items()}
    for i in range(4):
        x.copy_(_x(t,rank,17+i))
        z.copy_(rand(t,4096).bfloat16())
        projected=project()
        torch.mm(z,b.weight.t(),out=y)
        observe('local_mm',y,projected)
        ref_local=inplace(projected.clone())
        ref_wo=fused_mhc(ref_local,*state)
        ref_mhc=fused_mhc(inplace(x.clone()),*state)
        for name,(g,val) in graphs.items():
            g.replay()
            torch.npu.synchronize()
            if name.startswith('wo_'): observe(name,val,ref_wo)
            if name.endswith('_mhc'): observe(name,val,ref_mhc)
    _emit(t=t,rank=rank,checks=report)
    vals={name:[] for name in funcs}
    names=list(funcs)
    for i in range(len(names)):
        for name in names[i:]+names[:i]:
            g=graphs[name][0]
            # A warm replay also aligns the two ranks before event recording.
            g.replay()
            vals[name].append(_timing(g,unroll,20))
    torch.npu.synchronize()
    _emit(t=t,rank=rank,median_us={k:round(statistics.median(v),4) for k,v in vals.items()},
          samples_us={k:[round(a,4) for a in v] for k,v in vals.items()})


@torch.inference_mode()
def measure(runner,unroll=8):
    pg=existing_group()
    if pg is None:
        raise RuntimeError('The probe requires a vLLM TP2 HCCL group with ordinary finite timeouts')
    rank=dist.get_rank(pg)
    b=_find_wo(runner.model)
    # Both workers must see the same loaded Wo_B before entering the test.
    ready=torch.tensor([int(b is not None)],device='npu',dtype=torch.int32)
    dist.all_reduce(ready,group=pg)
    if int(ready.item())!=2:
        raise RuntimeError('Both TP2 workers need attention.adapter installed before the probe')
    initialize_fast()
    initialize()
    _emit(rank=rank,start=True,weight=list(b.weight.shape),unroll=unroll)
    for t in (6,5):
        _case(t,pg,b,rank,unroll)
    _emit(rank=rank,complete=True)


def install(*,unroll=8):
    global _installed
    if unroll not in (8,40):
        raise ValueError("Choose 8 or 40 repetitions per graph")
    if _installed: return False
    from vllm_ascend.worker.v2.model_runner import NPUModelRunner
    original=NPUModelRunner.load_model
    def load(runner,*args,**kwargs):
        result=original(runner,*args,**kwargs)
        measure(runner,unroll=unroll)
        return result
    NPUModelRunner.load_model=load
    _installed=True
    return True
