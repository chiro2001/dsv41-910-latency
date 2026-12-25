import torch
import torch.nn.functional as F
from fast_moe import *
from fast_moe import _clip_act,_gmm
from measure import compare
torch.npu.set_device(1)
torch.set_grad_enabled(False)
torch.manual_seed(123)
D='npu:1'
m=FastMoE(8,6,device=D,fused=True,fused_shared=True,overlap=True,fused_combine=True)
x=torch.randn(6,5120,dtype=BF,device=D)*5
p,ids=m.route(x)
q,scale=n.npu_dynamic_quant(x)
v,idx,grp,xs=m.dispatch(q,scale,ids)
z=_gmm(v.clone(),xs,grp,m.w13)
def dq(fn):
    q,s=fn
    return q.float()*s[:,None]
def act(z):
    return torch.ops._C_ascend.npu_dequant_swiglu_quant(x=z,activate_left=True,quant_mode=1,swiglu_mode=1,clamp_limit=10.,glu_alpha=1.,glu_bias=0.)
g,u=z.float().chunk(2,dim=-1)
ref=F.silu(g.clamp(max=10))*u.clamp(min=-10,max=10)
for label,fn in [('native',dq(_clip_act(z.clone()))),('custom',dq(act(z))),('fused',dq(m.up(v.clone(),xs,grp)))]:
    print(label,compare(fn,ref),compare(fn,F.silu(g)*u),compare(fn,F.silu(g.clamp(max=10))*u),compare(fn,F.silu(g)*u.clamp(min=-10,max=10)))
a=n.npu_quant_matmul(q,*m.s13,output_dtype=torch.int32)
b=a.float()*scale[:,None]*m.s13_fp
g,u=b.chunk(2,dim=-1)
ref=F.silu(g.clamp(max=10))*u.clamp(min=-10,max=10)
d=dq(torch.ops._C_ascend.npu_dequant_swiglu_quant(x=a,weight_scale=m.s13_fp,activation_scale=scale,activate_left=True,quant_mode=1,swiglu_mode=1,clamp_limit=10.))
print('shared',compare(d,ref),compare(d,F.silu(g)*u))
