from fast_moe import *
from fast_moe import _gmm
from bench import timing
import sys,time,json
D='npu:1'
torch.npu.set_device(1)
torch.manual_seed(123)
torch.set_grad_enabled(False)
e=8
i=int(sys.argv[1])
m=FastMoE(e,6,intermediate=i,device=D,fused=True,fused_shared=True)
x=torch.randn(6,5120,dtype=BF,device=D)
p,ids=m.route(x)
q,scale=n.npu_dynamic_quant(x)
v,idx,grp,xs=m.dispatch(q,scale,ids)
s=m.shared(q,scale)
a,ts=m.up(v.clone(),xs,grp)
mid=a.clone()
y=_gmm(mid,ts,grp,m.w2)
z=m(x)
l=torch.mm(x,m.gate,out_dtype=torch.float32)
print("GMM writes input",(mid!=a).int().sum().item(),a.numel())
print('inputs',i,z.float().norm().item(),grp.tolist())
def run(name,fn,check=None):
    out=fn()
    torch.npu.synchronize()
    if check is not None:
        if isinstance(out,tuple): out=out[0]
        out=out[:,:check.shape[1]] if check.ndim==2 else out
        err=((out.float()-check.float()).norm()/check.float().norm()).item()
    else:err=0
    r=timing(fn,warm=3,n_sample=7,reps=3,unroll=48)
    print(name,round(r['median_us'],2),round(r['p90_us'],2),round(err,6))
if 'gate' in sys.argv:
    run('gate_topk',lambda:n.npu_moe_gating_top_k(l,k=6,bias=m.bias,group_select_mode=1,norm_type=2,routed_scaling_factor=1.5),p)
    for out in [8,16,32,64,128,256]:
        w=torch.nn.functional.pad(m.gate,(0,out-e))
        for mode in ['NN','NT','NZ','NZT']:
            if mode=='NT': wt=w.T.contiguous().T
            elif mode=='NZT':wt=n.npu_format_cast(w.T.contiguous(),29).T
            elif mode=='NZ':wt=n.npu_format_cast(w,29)
            else:wt=w
            run('gate'+str(out)+mode,lambda:torch.mm(x,wt,out_dtype=torch.float32),l)
    run('mm bf16',lambda:(x@m.gate).float(),l)
    run('moefinalize',lambda:n.npu_moe_finalize_routing(y,s,None,None,p.to(BF),idx,ids,drop_pad_mode=2,k=6),z)
if 'tune' in sys.argv:
    w,sc,b=m.w13
    for c in [[],[1,0],[6,1],[16,1],[32,1]]:
        run('up'+str(c),lambda:torch.ops._C_ascend.grouped_matmul_swiglu_quant_v2(x=v.clone(), weight=[w], weight_scale=[sc.squeeze(1)], x_scale=xs,group_list=grp, weight_assist_matrix=[b], dequant_mode=0,group_list_type=1, swiglu_limit=10.,tuning_config=c),a)
    w,sc,b=m.w2
    for c in [[],[1,0],[6,1],[16,1],[32,1]]:
        run('down'+str(c),lambda:n.npu_grouped_matmul([a.clone()],[w], scale=[sc],bias=[b],per_token_scale=[ts],split_item=2,group_type=0,group_list=grp,group_list_type=1,output_dtype=BF,tuning_config=c)[0],y)
if 'final' in sys.argv:
    v2,inv,g2,xs2=n.npu_moe_init_routing_v2(q,ids,scale=scale,active_num=ids.numel(),expert_num=e,expert_tokens_num_type=1,expert_tokens_num_flag=True,active_expert_range=[0,e],quant_mode=-1,row_idx_type=1)
    print('inverse',inv.tolist(),idx.index_select(0,inv).tolist())
    ri=(inv//6).long()
    pp=p.flatten().index_select(0,inv)
    w,sc,b=m.w2
    for c in [[],[1,0],[6,1]]:
        run('final'+str(c),lambda:n.npu_grouped_matmul_finalize_routing(a.clone(),w,grp,scale=sc,bias=b,pertoken_scale=ts,shared_input=s,logit=pp,row_index=ri,output_bs=6,tuning_config=c),z)
