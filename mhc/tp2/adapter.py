"""In-place BF16 Wo_B reduction owned by the existing attention output buffer.

Preserve attention.adapter's _wo_a_bmm and, by default, Wo_B quant_method.
The stock GroupCoordinator API and its public out-of-place contract are intact.
"""
import os
import torch
import torch.distributed as dist
from . import existing_group

_original=None
_seen=set()


def _handles(impl,x,out):
    b=getattr(impl,'wo_b',None)
    if (not getattr(impl,'_lx_wo_bound',False) or b is None
        or getattr(impl,'n_local_groups',None)!=4 or b.tp_size!=2
        or not b.input_is_parallel or not b.reduce_results or b.return_bias
        or b.bias is not None or b.out_dtype is not None or b.custom_op is not None
        or type(b).__name__!='AscendRowParallelLinear'
        or type(b.quant_method).__name__!='AscendUnquantizedLinearMethod'
        or not impl._can_bypass_module_call(b) or torch.is_grad_enabled()
        or not isinstance(x,torch.Tensor) or not isinstance(out,torch.Tensor)
        or x.device.type!='npu' or x.device!=out.device or x.device!=b.weight.device
        or x.dtype!=torch.bfloat16 or out.dtype!=x.dtype or b.weight.dtype!=x.dtype
        or x.ndim!=3 or x.size(0) not in (5,6)
        or x.size(1)*x.size(2)!=16384 or out.shape!=(x.size(0),5120)
        or b.weight.shape!=(5120,4096) or not x.is_contiguous() or not out.is_contiguous()):
        return False
    cfg=impl.vllm_config.parallel_config
    return not (getattr(cfg,'enable_dbo',False) or getattr(cfg,'use_sequence_parallel_moe',False)
                or getattr(cfg,'enable_expert_parallel',False))


def install():
    global _original
    if _original is not None:
        return False
    from vllm_ascend.attention.dsa_v1 import AscendDSAImpl
    from vllm_ascend.utils import oproj_tp_enable, is_internal_npu_format
    mode=os.environ.get('LX_TP2_AR','copy')
    if mode not in ('copy','out'):
        raise ValueError('LX_TP2_AR must be copy or out')
    original=AscendDSAImpl._forward_o_proj

    def project(impl,o_proj_input,output):
        if (not _handles(impl,o_proj_input,output) or oproj_tp_enable()
            or is_internal_npu_format(output) or torch.is_autocast_enabled('npu')):
            return original(impl,o_proj_input,output)
        group=existing_group()
        if group is None:
            return original(impl,o_proj_input,output)
        b=impl.wo_b
        t=o_proj_input.size(0)
        z=impl._wo_a_bmm(o_proj_input.view(t,4,4096)).reshape(t,4096)
        direct=(mode=='out' and 'apply' not in vars(b.quant_method)
                and z.is_contiguous() and z.dtype==output.dtype)
        if direct:
            torch.mm(z,b.weight.t(),out=output)
        else:
            output.copy_(b.quant_method.apply(b,z,bias=None))
        # Never mutate a tensor passed through the out-of-place all_reduce API.
        # The original attention caller has explicitly supplied output as writable.
        dist.all_reduce(output,group=group)
        key=(t,direct)
        if key not in _seen:
            _seen.add(key)
            print('LX_TP2_AR active',t,'direct_out',direct,flush=True)
        return output

    _original=original
    AscendDSAImpl._forward_o_proj=project
    return True


def uninstall():
    global _original
    if _original is None:
        return False
    from vllm_ascend.attention.dsa_v1 import AscendDSAImpl
    AscendDSAImpl._forward_o_proj=_original
    _original=None
    return True
