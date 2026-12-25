from fast_moe import *
from fast_moe import _gmm
from bench import timing
import json,sys,statistics
torch.npu.set_device(1)
torch.manual_seed(123)
torch.set_grad_enabled(False)
D='npu:1'

def apply(m,x,kind,shared_stream):
    with_overlap='o' in kind
    if with_overlap:
        here=torch.npu.current_stream()
        shared_stream.wait_stream(here)
        with torch.npu.stream(shared_stream):
            uq,us=n.npu_dynamic_quant(x)
            shared=m.shared(uq,us)
    p,ids=m.route(x)
    b='b' in kind
    if b:
        q=x
        scale=None
    else: q,scale=n.npu_dynamic_quant(x)
    f='f' in kind
    v,idx,grp,xs=n.npu_moe_init_routing_v2(q,ids,scale=scale,active_num=ids.numel(),
        expert_num=m.e,expert_tokens_num_type=1,expert_tokens_num_flag=True,
        active_expert_range=[0,m.e],quant_mode=1 if b else -1,row_idx_type=int(f))
    a,ts=m.up(v,xs,grp)
    if f:
        ri=(idx//m.k).long()
        pp=p.flatten().index_select(0,idx)
    else:
        y=_gmm(a,ts,grp,m.w2)
    if with_overlap:
        here.wait_stream(shared_stream)
    else:
        if b: q,scale=n.npu_dynamic_quant(x)
        shared=m.shared(q,scale)
    if f:
        w,sc,bias=m.w2
        return n.npu_grouped_matmul_finalize_routing(a,w,grp,scale=sc,bias=bias,pertoken_scale=ts,
            shared_input=shared,logit=pp,row_index=ri,output_bs=x.shape[0]).bfloat16()
    if 'c' in kind:
        return n.npu_moe_finalize_routing(y,shared,None,None,p.to(BF),idx,ids,drop_pad_mode=2,k=m.k)
    return n.npu_moe_token_unpermute(y,idx,probs=p.bfloat16())+shared

def main():
    stream=torch.npu.Stream()
    cases=sys.argv[1:] or ['6:8:6:2304','5:8:3:1152']
    for case in cases:
        t,e,k,i=map(int,case.split(':'))
        m=FastMoE(e,k,intermediate=i,device=D,fused=True,fused_shared=True)
        x=torch.randn(t,5120,dtype=BF,device=D)
        y=m(x)
        print(case,y.float().norm().item(),torch.bincount(m.route(x)[1].cpu().flatten()).tolist())
        for kind in ['orig','n','c','f','bc','bf','bo','boc','bof']:
            fn=(lambda:m(x)) if kind=='orig' else (lambda:apply(m,x,kind,stream))
            z=fn()
            err=((z.float()-y.float()).norm()/y.float().norm()).item()
            r=timing(fn,warm=3,n_sample=9,reps=3,unroll=12)
            print(json.dumps(dict(case=case,kind=kind,err=err,**r)),flush=True)
if __name__=='__main__':main()
