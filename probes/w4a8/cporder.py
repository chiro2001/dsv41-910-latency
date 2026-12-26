"""Inspect K-tile summation order with FP32 cancellation probes."""
import torch
import torch_npu
from cp32 import tile_order


@torch.inference_mode()
def probe():
    x=torch.ones(6,5120,device='npu')
    cols=torch.arange(1024)
    observed=[]
    # A partial sum of +2**65 and -2**65 wipes out a preceding
    # unit contribution and preserves a following one. Recover the
    # per-group rank of all 40 K tiles using only FP32 output values.
    for a in range(40):
        result=[]
        for first in (0,16,32):
            w=torch.zeros(1024,5120)
            w[:,a*128]=2.**65
            w[:,a*128+64]=-2.**65
            w[cols,((cols%16+first)%40)*128+96]=1.
            y=(x@w.npu().t())[0].cpu().view(64,16)
            result.append(y)
        observed.append(torch.cat(result,1)[:,:40].int())
    a=torch.stack(observed,1)
    order=a.sum(1).argsort(1)
    idx=torch.arange(40)
    assert torch.equal(a.sum(1).sort(1).values,idx.expand(64,-1)+1)
    assert (a.diagonal(dim1=1,dim2=2)==1).all()
    expect=torch.cat((tile_order().repeat_interleave(3,dim=0),idx.expand(4,-1)))
    assert torch.equal(order,expect), 'FP32 summation order differs on this system'
    print('order checked',*a.shape,torch.unique(order,dim=0).size(0),flush=True)


if __name__=='__main__':
    import tprun
    tprun.load()
    probe()
