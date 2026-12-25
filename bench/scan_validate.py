import argparse
import torch
import torch_npu
import triton
import triton.language as tl
from scan910 import _prefix_1k_guarded


@triton.jit
def _ordinal(mass,threshold,selected,fast:tl.constexpr):
    i=tl.program_id(0)
    j=tl.arange(0,1024)
    t=tl.load(threshold+i)
    z=tl.load(mass+i*1024+j)
    if fast:
        p=_prefix_1k_guarded(z,t)
    else:
        p=tl.cumsum(z,axis=0)
    a=tl.min(tl.where(p>t,j,1024),0)
    tl.store(selected+i,a)


def compare(n,seed):
    gen=torch.Generator('cpu').manual_seed(seed)
    def rand(*shape):return torch.rand(*shape,generator=gen)
    z=rand(n,1024).pow(rand(n,1)**2*200)
    z[:n//4]=rand(n//4,1024)
    z[n//8:n//4]=(z[n//8:n//4]>.4)*1.
    z[:5].zero_()
    z[:,-2:]=0.
    s=z.double().cumsum(1)
    thr=(s[:,-1]*rand(n)).float()
    lo=s[::2].gather(1,(rand(n//2,1)*1024).long()).flatten().float()
    thr[::2]=lo
    thr[2::4]=lo[1::2]*(1+0.0003*(rand(n//4)-0.5))
    native=torch.empty(n,dtype=torch.int32,device='npu')
    alt=torch.empty_like(native)
    data=z.npu()
    ts=thr.npu()
    _ordinal[(n,)](data,ts,native,False)
    _ordinal[(n,)](data,ts,alt,True)
    err=(native!=alt).nonzero().flatten().tolist()
    print('checked',n,seed,'mismatch',len(err),err[:3])
    assert not err


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--repeat',type=int,default=4)
    p.add_argument('--n',type=int,default=4096)
    a=p.parse_args()
    torch.npu.set_device(0)
    torch.set_num_threads(2)
    for seed in range(a.repeat):compare(a.n,seed+130)


if __name__=='__main__':main()
