from fast_moe import *
from fast_moe import _gmm, _tuned
import time
D='npu:1'
torch.npu.set_device(1)
torch.manual_seed(123)
torch.set_grad_enabled(False)

def slow_pack(w):
    """Build the distinct physical layout expected by the A3 auto-tiled W4A8 GMM.

    Standard NZ stores [E,K,N/2] int8. The tuned kernel reads [E,N,K/2] NZ
    while ACL still expects the original [E,K,N/8] logical int32 shape.
    Neither the channel scales nor the per-channel correction bias change.
    """
    e,k,n8 = w.shape
    raw = n.npu_format_cast(w.view(torch.int8),2)
    dst = torch.empty((e,n8*8,k//2),device=w.device,dtype=torch.int8)
    for start in range(0,e,4):
        sl = slice(start,start+4)
        # Work in FP16 for these exact small integer operations. INT8 shifts
        # on this runtime can fall back to a much slower conversion path.
        f = raw[sl].half()
        high = (f * .0625).floor()
        low = f - ((f + 8.) * .0625).floor() * 16.
        signed = torch.stack((low,high),dim=-1).flatten(-2)
        flat = signed.transpose(-1,-2).contiguous().view(-1,k)
        pi = n.npu_convert_weight_to_int4pack(flat.int())
        dst[sl].copy_(pi.view(torch.int8).view(-1,n8*8,k//2))
    return n.npu_format_cast(dst,29).view(torch.int32).contiguous().view_as(w)


m=FastMoE(16,6,device=D,fused=True,fused_shared=True)
for wt in [m.w13,m.w2]:
    w=wt[0]
    for fn in [slow_pack,transposed_int4_nz,transposed_int4_nz]:
        torch.npu.synchronize()
        t=time.perf_counter()
        r=fn(w)
        torch.npu.synchronize()
        print(w.shape,fn.__name__,(time.perf_counter()-t)*1e3)
        if fn==slow_pack: ref=r
        else:
            x=torch.randint(-127,128,(36,w.shape[1]),device=D,dtype=torch.int8)
            scale=torch.ones(36,device=D)*.003
            grp=torch.tensor([2]*12+[3]*4,device=D,dtype=torch.long)
            y=_tuned(x.clone(),scale,grp,wt,ref)
            z=_tuned(x.clone(),scale,grp,wt,r)
            print((z!=y).int().sum().item(),(z.float()-y.float()).norm().item())
            assert torch.equal(y.cpu(),z.cpu())
