"""Verify both fusion variants against two original kernels, including whole pages."""
import torch
import torch_npu
import qkv
from chain import buffers,launch
from front import Front


@torch.inference_mode()
def test(t, stream):
    data=buffers(t,stream,4,1782)
    inp,weights,ws,nz,buf,q,sx,ab,rows,s,keep,gen=data
    cache=torch.full((512,512),-77.,dtype=torch.bfloat16,device='npu')
    def rand(n):
        return torch.randn(n,dtype=torch.bfloat16,device='npu')
    qg,kg=rand(1280),rand(512)
    phase=torch.randn(t,32,device='npu').repeat_interleave(2,dim=1).view(t,1,1,64)
    a,b=phase.cos(),phase.sin()
    variants=[Front('asc'),Front('pto')]
    checked=0
    for start in (0,126,512-t):
        ids=torch.arange(start,start+t,dtype=torch.int32)
        xy=torch.stack([ids//128,ids%128],dim=1).npu()
        for j,cur in enumerate(rows):
            cache.fill_(-77.)
            launch(s,t,1,7,cur)
            _,qi,qs=qkv.run(ab[j],qg,kg,a,b,cache.view(4,128,1,512),xy,4)
            ref=[x.cpu() for x in (qi,qs,cache)]
            assert (ref[-1]!=-77.).any(-1).sum()==t
            for op in variants:
                cache.fill_(-77.)
                new=op(s,t,cur,qg,kg,a,b,cache,xy)
                for ix,(out,expected) in enumerate(zip([*new,cache],ref)):
                    y=out.cpu()
                    assert torch.equal(y,expected),(t,start,j,ix,(y!=expected).sum().item())
                    checked+=y.numel()
    print('front checked',t,checked,flush=True)


if __name__=='__main__':
    torch.npu.set_device(0)
    torch.npu.config.allow_internal_format=True
    qkv.initialize()
    stream=torch.npu.current_stream()
    for t in (6,5):
        test(t,stream)
