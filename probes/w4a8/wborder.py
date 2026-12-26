"""Measure the BF16 1024x5120 projection reduction order in 64-wide tiles."""
import torch
import torch_npu


@torch.inference_mode()
def probe(t):
    x=torch.ones(t,1024,device='npu',dtype=torch.bfloat16)
    cols=torch.arange(5120)
    result=[]
    for a in range(16):
        w=torch.zeros(1024,5120,dtype=torch.bfloat16)
        w[a*64]=2.**48
        w[a*64+16]=-2.**48
        w[(cols%16)*64+48,cols]=1.
        result.append((x@w.npu())[0].cpu().int().view(320,16))
    rank=torch.stack(result,1)
    assert torch.equal(rank.sum(1).sort(1).values,torch.arange(1,17).expand(320,-1))
    assert (rank.diagonal(dim1=1,dim2=2)==1).all()
    order=rank.sum(1).argsort(1)
    from wob import order as expected
    assert torch.equal(order,expected().repeat_interleave(16,dim=0)), 'WoB reduction order differs'
    uniq,ids=torch.unique(order,dim=0,return_inverse=True)
    print('WoB order checked',t,*rank.shape,len(uniq),flush=True)


if __name__=='__main__':
    import tprun
    tprun.load()
    for t in (6,5):probe(t)
