"""Fixed rank-order FP32 sum of the BF16 blocks returned by AllGather."""
import torch
import triton
import triton.language as tl


@triton.jit
def _lx_rank_order_sum(x, out, SIZE: tl.constexpr, WORLD: tl.constexpr):
    idx=tl.program_id(0)*1024+tl.arange(0,1024)
    total=tl.load(x+idx).to(tl.float32)
    for i in tl.static_range(1,WORLD):
        total=total+tl.load(x+i*SIZE+idx).to(tl.float32)
    tl.store(out+idx,total.to(tl.bfloat16))


def combine(gathered,out,world):
    n=out.numel()
    if (world not in (2,8) or n not in (5*5120,6*5120) or gathered.numel()!=n*world
            or not out.is_contiguous() or not gathered.is_contiguous()
            or gathered.device!=out.device or gathered.dtype!=out.dtype or out.dtype!=torch.bfloat16):
        raise ValueError('Expected contiguous T5/T6 contributions in rank order')
    _lx_rank_order_sum[(n//1024,)](gathered,out,n,world)
