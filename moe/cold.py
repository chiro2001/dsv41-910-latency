"""Measure independent per-layer buffers to avoid unrealistically hot expert weights."""
import torch,json,sys
from fast_moe import FastMoE,prepare_tuned,BF
from bench import timing
from measure import compare
torch.npu.set_device(1)
torch.manual_seed(123)
torch.set_grad_enabled(False)
D='npu:1'
for e,k,t,i in [(16,6,6,2304),(16,6,6,1152),(8,6,6,2304),(8,6,6,1152),(8,3,5,2304),(8,3,5,1152),(32,6,6,2304)]:
    count=8
    models=[FastMoE(e,k,intermediate=i,device=D,seed=123+j,fused=True,fused_shared=True,overlap=True,fused_combine=True) for j in range(count)]
    weights=[prepare_tuned(m.w13,m.w2) for m in models]
    x=torch.randn(t,5120,dtype=BF,device=D)
    active=[m.route(x)[1].cpu().unique().numel() for m in models]
    info=dict(e=e,k=k,i=i,t=t,layers=count,active=active)
    def run():
        for m in models:y=m(x)
        return y
    y=run()
    for label in ['plain','orig','up','down','both','orig2']:
        for m,(u,d) in zip(models,weights):
            m.fused_shared=m.fused=m.fused_combine=label!='plain'
            if not hasattr(m,'cached_stream'):m.cached_stream=m.stream
            m.stream=m.cached_stream if label!='plain' else None
            m.tuned_weights=(u if label in ['both','up'] else None, d if label in ['both','down'] else None)
        z=run()
        cmp=compare(z,y)
        assert cmp['cosine']>.999
        res=timing(run,warm=3,n_sample=13,reps=3,unroll=2)
        res={k:([round(t/count,3) for t in v] if k=='all_us' else round(v/count,3)) for k,v in res.items()}
        print(json.dumps(dict(info,mode=label,**cmp,**res)),flush=True)
    del models,weights,m,u,d
