"""Probe grouped Wo_A at one TP8 group."""
import json
import torch
from wob import order as expected
import torch_npu as n


@torch.inference_mode()
def probe(t):
    x=torch.ones(t,1,4096,device='npu',dtype=torch.bfloat16)
    cols=torch.arange(1024)
    result={'ND':[],'NZ':[]}
    for a in range(32):
        tmp={k:[] for k in result}
        for off in (0,16):
            w=torch.zeros(4096,1024,dtype=torch.bfloat16)
            w[a*128]=2.**48
            w[a*128+16]=-2.**48
            w[(cols%16+off)*128+64,cols]=1.
            w=w.view(1,4096,1024).npu()
            for name,v in [('ND',w),('NZ',n.npu_format_cast(w,29))]:
                y=project(x,v,None,1,False)
                tmp[name].append(y[0].cpu().int().view(64,16))
        for name in result:result[name].append(torch.cat(tmp[name],dim=1))
    for name,rows in result.items():
        rank=torch.stack(rows,1)
        assert torch.equal(rank.sum(1).sort(1).values,torch.arange(1,33).expand(64,-1))
        assert (rank.diagonal(dim1=1,dim2=2)==1).all()
        order=rank.sum(1).argsort(1)
        ref=torch.arange(32).expand(64,-1).clone()
        if name=='ND':
            paired=expected().repeat_interleave(3,dim=0)
            ref[:60]=(2*paired[:,:,None]+torch.arange(2)).view(60,32)
        assert torch.equal(order,ref),(name,t,order)
        print(json.dumps(dict(proj='a',layout=name,t=t,k=128,groups=64,
                              orders=order.unique(dim=0).size(0),checked=rank.numel())),flush=True)


if __name__=='__main__':
    torch.npu.set_device(0)
    torch.npu.config.allow_internal_format=True
    from vllm_ascend.models.deepseek_v4.grouped_wo_a import grouped_wo_a_projection as project
    for t in (6,5):probe(t)
