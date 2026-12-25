"""TP=2 probes use only the vLLM worker's existing ProcessGroupHCCL."""
import os
from pathlib import Path
import torch
import torch.distributed as dist

from .. import mhc910 as m
_loaded=False


def existing_group():
    """Return the live, ordinary two-member TP group, or None for all other routes."""
    if not (dist.is_available() and dist.is_initialized()) or dist.get_world_size()!=2:
        return None
    from vllm.distributed import get_tp_group
    from vllm.distributed.utils import get_distributed_timeout_or_none
    from torch.distributed.constants import default_pg_timeout
    tp=get_tp_group()
    if (tp.world_size!=2 or tuple(tp.ranks)!=(0,1) or tp.device_group is None
        or tp.device_communicator is None or tp.device_communicator.device_group is not tp.device_group
        or getattr(tp.device_communicator,'quantized_ar',None) is not None
        or getattr(tp,'dead_dp_ranks',None)):
        return None
    pg=tp.device_group
    if (str(dist.get_backend(pg)).lower()!='hccl' or dist.get_world_size(pg)!=2
        or dist.get_rank(pg)!=tp.rank_in_group or dist.get_rank()!=tp.rank_in_group):
        return None
    configured=get_distributed_timeout_or_none()
    timeout=default_pg_timeout if configured is None else configured
    if timeout.total_seconds()<=0:
        return None
    for name in ('HCCL_EXEC_TIMEOUT','HCCL_CONNECT_TIMEOUT'):
        v=os.environ.get(name)
        if v is not None and (not v.isdigit() or int(v)<=0):
            return None
    return pg


def initialize():
    global _loaded
    if not _loaded:
        m.initialize()
        torch.ops.load_library(str(Path(__file__).resolve().parent/'build/mhc910_tp2.so'))
        _loaded=True


def collect(x,pg):
    """Concatenation order follows TP process-group rank, matching vLLM."""
    t=x.size(0)
    if (pg is None or x.ndim!=2 or t not in (5,6) or x.size(1)!=5120 or
            x.dtype!=torch.bfloat16 or not x.is_contiguous() or x.device.type!='npu'):
        raise ValueError('Expected contiguous TP2 BF16[5|6,5120] on NPU and a live group')
    parts=x.new_empty((2*t,5120))
    dist.all_gather_into_tensor(parts,x,group=pg)
    return parts


def launch(parts,r,pre,post,comb,w,s,b,g,ne=m.NORM_EPS,he=m.HC_EPS,iters=m.ITERS,*,diagnostic=False):
    return torch.ops.lxr_mhc910_tp2.forward(parts,r,pre,post,comb,w,s,b,g,ne,he,iters,236 if diagnostic else 204)


def reduce_and_mhc(x,*args,pg,diagnostic=False):
    result=launch(collect(x,pg),*args,diagnostic=diagnostic)
    if not diagnostic:
        return result[:5]
    n=x.size(0)
    # Read only the diagnostic BF16 sum at the tail of the temporary.
    return *result[:5],result[-1][-n*2560:].view(torch.bfloat16).reshape(n,5120)
