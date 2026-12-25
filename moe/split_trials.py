"""Control the active expert set through gate bias to measure timing sensitivity."""
import torch,json,sys
from fast_moe import FastMoE,prepare_tuned,BF
from bench import timing
from measure import compare
torch.npu.set_device(1)
torch.manual_seed(123)
torch.set_grad_enabled(False)
D='npu:1'
for e,k,t,i,counts in [(16,6,6,2304,[6,8,10,12,14,16]),(16,6,6,1152,[6,10,14,16]),(8,3,5,2304,[3,6,8]),(8,3,5,1152,[3,6,8])]:
    m=FastMoE(e,k,intermediate=i,device=D,fused=True,fused_shared=True,overlap=True,fused_combine=True)
    x=torch.randn(t,5120,dtype=BF,device=D)
    u,d=prepare_tuned(m.w13,m.w2)
    bias=m.bias.clone()
    for limit in counts:
        m.bias=bias.clone()
        if limit<e:m.bias[limit:]=-10.
        p,ids=m.route(x)
        counts=torch.bincount(ids.cpu().flatten().long(),minlength=e)
        info=dict(e=e,k=k,i=i,t=t,limit=limit,active=int((counts>0).sum()),counts=counts.tolist())
        print(info)
        m.tuned_weights=None
        y=m(x)
        for label,wt in [('orig',None),('up',(u,None)),('down',(None,d)),('both',(u,d))]:
            m.tuned_weights=wt
            z=m(x)
            cmp=compare(z,y)
            assert cmp['cosine']>.999
            res=timing(lambda:m(x),warm=3,n_sample=9,reps=2,unroll=8)
            print(json.dumps(dict(info,mode=label,**cmp,**res)),flush=True)
    del m
