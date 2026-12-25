"""Direct L0B load of an offline-reordered INT4 tensor. Shapes as in tpbuild.py."""
import torch,torch_npu as n, tprun
from pathlib import Path
import numpy as np
upcols=[320,320,320,320,320,640,128,128,64,320]
downcols=[512,640,1024,256,320]

def load():
    tprun.load()
    torch.ops.load_library(str(Path("p0build/a3streambuild/liblx_a3_stream.so").resolve()))

def byte_transpose(raw):
    # Each pair of packed rows [a,b] holds n0,n1 in the low and high nibble.
    # Transpose the 2x2 matrix of signed INT4 entries within each pair.
    a,b=raw.view(raw.size(0),raw.size(1)//2,2,-1).half().unbind(2)
    ah=(a*.0625).floor()
    bh=(b*.0625).floor()
    low=a-ah*16.+(b-((b+8.)*.0625).floor()*16.)*16.
    high=ah-(ah*.0625).floor()*16.+bh*16.
    return torch.stack((low,high),dim=-1).flatten(-2).to(torch.int8).transpose(1,2).contiguous()

def pack(w,width):
    e,k,n8=w.shape
    raw=n.npu_format_cast(w.view(torch.int8),2)
    out=torch.empty((e,k,n8),device=w.device,dtype=torch.int32)
    for i in range(0,e,8):
        sl=slice(i,i+8)
        b=byte_transpose(raw[sl])
        x=b.view(-1,n8*8//width,width,k//64,32).transpose(2,3).contiguous()
        out[sl].view(torch.int8).copy_(x.view(-1,k,n8*4))
    return out

def routes(count,layers=40,draft=False):
    ids=np.sort(np.load('routes.npz')['draft128' if draft else 'target128'][:count,:layers].astype(np.int32),axis=-1)
    hits=(ids[...,None]==ids[...,None,:]).sum(-1)
    return torch.tensor(((ids<<8)|hits).astype(np.int32),device='npu')

@torch.inference_mode()
def smoke():
    load()
    gen=torch.Generator(device='npu:0').manual_seed(954)
    for k,nc in [(5120,640),(320,5120)]:
        # Full-width but few experts for a quick check.
        w,s,b=tprun._w4(12,k,nc,'npu:0',gen)
        q=torch.randint(-128,128,(36,k),device='npu',dtype=torch.int8,generator=gen)
        tags=(torch.arange(12,dtype=torch.int32,device='npu')*256+3).repeat_interleave(3)
        ref=torch.ops.lx_a3_stream.gemm(q,tags,w,s,320 if k==5120 else 512,2).cpu()
        for i,width in enumerate(upcols if k==5120 else downcols):
            packed=pack(w,width)
            y=torch.ops.lx_p0_stream.gemm(q,tags,packed,s,i,0).cpu()
            print('verify',k,i,width,int((ref!=y).sum()),ref.numel(),ref[0,:4],y[0,:4],flush=True)
            assert torch.equal(ref,y)
if __name__=='__main__':smoke()
