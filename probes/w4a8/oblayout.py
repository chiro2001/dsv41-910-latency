"""Compare FP32 reduction order for three installed Wo_B weight layouts."""
import json
import torch
import torch_npu as n
from wob import order as expected


@torch.inference_mode()
def probe(t):
    x=torch.ones(t,1024,device='npu',dtype=torch.bfloat16)
    cols=torch.arange(5120)
    result={}
    for a in range(16):
        w=torch.zeros(1024,5120,dtype=torch.bfloat16)
        w[a*64]=2.**48
        w[a*64+16]=-2.**48
        w[(cols%16)*64+48,cols]=1.
        w=w.npu()
        for name,f in (('ND',lambda:x@w),('NT',lambda:torch.nn.functional.linear(x,w.T.contiguous())),
                       ('NZ',lambda:torch.nn.functional.linear(x,n.npu_format_cast(w.T.contiguous(),29)))):
            result.setdefault(name,[]).append(f()[0].cpu().int().view(320,16))
    for name,rows in result.items():
        rank=torch.stack(rows,1)
        assert torch.equal(rank.sum(1).sort(1).values,torch.arange(1,17).expand(320,-1))
        assert (rank.diagonal(dim1=1,dim2=2)==1).all()
        order=rank.sum(1).argsort(1)
        ref=expected().repeat_interleave(16,dim=0) if name=='ND' else torch.arange(16).expand(320,-1)
        assert torch.equal(order,ref),(name,t,order)
        print(json.dumps(dict(proj='b',layout=name,t=t,k=64,groups=320,
                              orders=order.unique(dim=0).size(0),checked=rank.numel())),flush=True)


if __name__=='__main__':
    torch.npu.set_device(0)
    torch.npu.config.allow_internal_format=True
    for t in (6,5):probe(t)
