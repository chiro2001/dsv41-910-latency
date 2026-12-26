"""Probe the K-reduction order distribution for replicated Engram WKV."""
from collections import Counter
from itertools import groupby
import torch
import torch_npu as n

@torch.inference_mode()
def test():
    # A BF16 cancellation pair erases prior tile contributions. Count the
    # smaller terms that survive, per output column and per K probe.
    torch.npu.set_device(0)
    x=torch.zeros((6,6144),dtype=torch.bfloat16)
    for i,t in enumerate([0,5,19,37,64,79]):
        x[i,48::64]=1
        x[i,t*64]=2.**44
        x[i,t*64+16]=-2.**44
    x=x.npu()
    seen={}
    for sz in (25600,3200,3328,3456,3584,3712,3840,4096,4608,5120,6144,6400,7680,8192,10240,12800):
        w=torch.ones(sz,6144,dtype=torch.bfloat16,device='npu')
        for nz in (False,True):
            weight=n.npu_format_cast(w,29) if nz else w
            z=torch.nn.functional.linear(x,weight).cpu().to(torch.int32).T
            assert (z.view(sz//16,16,6)==z[::16,None,:]).all()
            key=[seen.setdefault(tuple(row),len(seen)) for row in z[::16].tolist()]
            c=Counter(key)
            seq=[(k,16*len(list(g))) for k,g in groupby(key)]
            if sz==25600 and not nz:
                print('WKV signature',list(seen.items())[:28],flush=True)
                base=c
            ratio=min(base[i]//count for i,count in c.items())
            available=sum(min(base[i],8*c[i]) for i in base)*16
            print('WKV',sz,nz,len(seq),len(c),'cover',available,'min',ratio,'group',list(c.items())[:28],'runs',seq[:23],flush=True)

if __name__=='__main__':test()
