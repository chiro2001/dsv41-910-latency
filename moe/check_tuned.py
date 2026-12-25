from fast_moe import *
from fast_moe import _gmm,_tuned
from bench import timing
from measure import compare
import sys,time,json
torch.npu.set_device(1)
torch.set_grad_enabled(False)
torch.manual_seed(123)
D='npu:1'
for case in sys.argv[1:] or ['6:8:6:2304','5:8:3:2304','6:16:6:2304','6:16:6:1152','5:8:3:1152']:
    t,e,k,i=map(int,case.split(':'))
    m=FastMoE(e,k,intermediate=i,device=D,fused=True,fused_shared=True,overlap=True,fused_combine=True)
    x=torch.randn(t,5120,dtype=BF,device=D)
    org=m(x)
    torch.npu.synchronize()
    r=time.perf_counter()
    wt=prepare_tuned(m.w13,m.w2)
    torch.npu.synchronize()
    meta=dict(case=case,pack_ms=(time.perf_counter()-r)*1e3)
    agg={}
    for trial in range(3):
        if trial==1: x=torch.randn_like(x)*5
        if trial==2: x=x[0].expand_as(x).contiguous()
        m.tuned_weights=None
        p,ids=m.route(x)
        q,scale=n.npu_dynamic_quant(x)
        v,idx,grp,xs=m.dispatch(q,scale,ids)
        z=_gmm(v.clone(),xs,grp,m.w13)
        zt=_tuned(v.clone(),xs,grp,m.w13,wt[0])
        a,ts=m.up(v,xs,grp)
        d=_gmm(a.clone(),ts,grp,m.w2)
        dt=_tuned(a.clone(),ts,grp,m.w2,wt[1])
        org=m(x)
        m.tuned_weights=wt
        out=m(x)
        cmp=compare(out,org)
        info=dict(meta,trial=trial,active=int((grp>0).sum().item()),up=compare(zt,z),down=compare(dt,d),total=cmp)
        print(json.dumps(info),flush=True)
        assert info['up']['relative_l2']<.001 and info['down']['relative_l2']<.001 and cmp['cosine']>.999
        if trial==0:
            for mode in [False,True]:
                m.tuned_weights=wt if mode else None
                agg[str(mode)]=timing(lambda:m(x),warm=4,n_sample=11,reps=3,unroll=12)
    print(json.dumps(dict(meta,timings=agg)))
    del m
