"""Verify CANN and vLLM on unpadded TP8 W4A8 NZ tensors with real channel counts."""
import json

import torch
import torch_npu as n

from runner.w2pad910 import pad_activation,pad_weight
from moe.fast_moe import load_custom, _w4, _gmm


def scenario(t,e,topk,seed,pack=None):
    gen=torch.Generator(device='npu').manual_seed(seed)
    up=_w4(e,5120,576,'npu',gen,pack=pack)
    down=_w4(e,288,5120,'npu',gen,pack=pack)
    x=torch.randn(t,5120,generator=gen,device='npu').bfloat16()
    p,ids=torch.topk(torch.rand(t,e,generator=gen,device='npu'),topk)
    p=p/p.sum(1,keepdim=True)
    return up,down,x,ids.int().contiguous(),p.contiguous()


def routing(x,ids,e):
    return n.npu_moe_init_routing_v2(
        x,ids,active_num=ids.numel(),expert_num=e,expert_tokens_num_type=1,
        expert_tokens_num_flag=True,active_expert_range=[0,e],quant_mode=1)


def act(w,q,sx,groups):
    return torch.ops._C_ascend.grouped_matmul_swiglu_quant_v2(
        x=q,weight=[w[0]],weight_scale=[w[1].squeeze(1)],x_scale=sx,
        group_list=groups,weight_assist_matrix=[w[2]],dequant_mode=0,
        group_list_type=1,swiglu_limit=10.)


def padded_down(down):
    w,sc,b=down
    assert w.shape[1:]==(288,640)
    nd=n.npu_format_cast(w.view(torch.int8),2)
    return n.npu_format_cast(pad_weight(nd),29).view(torch.int32).contiguous(),sc,b


def padded_up(up):
    w,sc,b=up
    e=len(w)
    raw=n.npu_format_cast(w.view(torch.int8),2).view(e,5120,2,144)
    # NZ uses the storage descriptor. Allocate a true 3D base after the 4D pad.
    full=torch.nn.functional.pad(raw,(0,16)).view(e,5120,320).clone()
    scale=torch.nn.functional.pad(sc.view(e,2,288),(0,32)).view(e,1,640)
    bias=torch.nn.functional.pad(b.view(e,2,288),(0,32)).view(e,640)
    return n.npu_format_cast(full,29).view(torch.int32).contiguous(),scale,bias


def native(up,down,x,ids,p):
    q,idx,groups,sx=routing(x,ids,up[0].shape[0])
    mid,sm=act(up,q,sx,groups)
    assert down[0].shape[1]==320
    # Some GMM versions reuse the supplied INT8 buffer as workspace.
    # Preserve the original output from the 320-wide independent control.
    out=_gmm(pad_activation(mid) if mid.shape[1]==288 else mid.clone(),sm,groups,down)
    y=n.npu_moe_token_unpermute(out,idx.abs(),probs=p.bfloat16())
    return y,mid,sm,out,idx


@torch.inference_mode()
def check():
    for t,e,topk in ((6,384,6),(5,128,3)):
        up,down,x,ids,p=scenario(t,e,topk,4876+t)
        q,idx,groups,sx=routing(x,ids,e)
        print('routed',t,[v.shape for v in (q,idx,groups,sx)],groups.sum().item(),flush=True)
        mid,sm=act(up,q,sx,groups)
        print('act',t,mid.shape,sm.shape,sm.float().mean().item(),flush=True)
        wd=padded_down(down)
        out=_gmm(pad_activation(mid),sm,groups,wd)
        print('down',t,out.shape,out.float().norm().item(),flush=True)
        y=n.npu_moe_token_unpermute(out,idx.abs(),probs=p.bfloat16())
        assert torch.isfinite(y).all() and y.abs().sum()>0
        ref,ma,ms,full,_=native(padded_up(up),wd,x,ids,p)
        diffs=[]
        for tag,left,right in [('mid',ma,pad_activation(mid)),('scale',ms,sm),('out',full,out),('y',ref,y)]:
            a,b=left.cpu(),right.cpu()
            if not torch.equal(a,b):
                neq=a!=b
                ix=tuple(torch.nonzero(neq)[0].tolist())
                diffs.append((tag,int(neq.sum()),float((a.float()-b.float()).abs().max()),ix,a[ix].item(),b[ix].item()))
        assert not diffs,diffs
        print(json.dumps(dict(t=t,experts=e,topk=topk,seed=4876+t,
                              weights=[list(w.shape) for w in (up[0],down[0])],
                              formats=[int(n.get_npu_format(w)) for w in (up[0],down[0])],
                              mid=list(mid.shape),output=list(y.shape),k=320,finite=True)),flush=True)


if __name__=='__main__':
    torch.npu.set_device(0)
    torch.npu.config.allow_internal_format=True
    load_custom()
    check()
