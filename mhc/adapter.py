"""Opt-in adapter for vllm-ascend 0.35.0rc1, DeepSeek V4.1 A3 workers.

Call install() in each model worker after torch.npu.set_device and before
compilation. This only affects the running Python process. Retains the original
call path outside 5/6-token BF16 W4A8 decode. uninstall() restores the methods.
"""
import torch
from . import mhc910 as m

_SAVED = None
_SEEN = set()


@torch.library.custom_op("lxr_v41::mhc910",mutates_args=())
def _boundary(
    x:torch.Tensor, residual:torch.Tensor, pre:torch.Tensor, post:torch.Tensor,
    comb:torch.Tensor, projection:torch.Tensor, scale:torch.Tensor, base:torch.Tensor,
    gamma:torch.Tensor, norm_eps:float, hc_eps:float, iterations:int,
) -> tuple[torch.Tensor,torch.Tensor,torch.Tensor,torch.Tensor,torch.Tensor]:
    args=(x,residual,pre,post,comb,projection,scale,base,gamma,norm_eps,hc_eps,iterations)
    contiguous = all(z.is_contiguous() for z in args[:9])
    key = (x.shape[0],contiguous)
    if key not in _SEEN:
        print("mhc910 call",x.shape,"contiguous",contiguous,flush=True)
        _SEEN.add(key)
    if contiguous:
        return m.fused_mhc(*args)
    return m.native_mhc(*args)


@_boundary.register_fake
def _fake(x,residual,pre,post,comb,projection,scale,base,gamma,norm_eps,hc_eps,iterations):
    return tuple(torch.empty_like(a,memory_format=torch.contiguous_format)
                 for a in (residual,x,post,comb,pre))


def _handles(layer,x,r,norm):
    return (x.device.type=='npu' and x.dtype==r.dtype==norm.weight.dtype==torch.bfloat16
            and x.ndim==2 and x.shape[1]==m.H and x.shape[0] in (5,6)
            and r.shape==(x.shape[0],4,m.H)
            and layer.hc_mult==4 and layer.hc_sinkhorn_iters==20
            and not layer.use_deepgemm_mega_mhc)


def install():
    """Return True on first install and False on subsequent calls."""
    global _SAVED
    if _SAVED is not None:
        return False
    m.initialize()
    from vllm_ascend.models.deepseek_v41.model import DeepseekV41DecoderLayer, MHCMixes
    cls = DeepseekV41DecoderLayer
    original_ffn = cls._forward_ffn
    original_attention = cls._try_fuse_attention_input

    def ffn(self,x,residual,attn_mixes,input_ids,image_token_mask=None):
        norm = self.post_attention_layernorm
        if not _handles(self,x,residual,norm):
            return original_ffn(self,x,residual,attn_mixes,input_ids,image_token_mask)
        r,y,post,comb,pre = _boundary(*self._mega_mhc_args(
            x,residual,attn_mixes,projection=self.hc_ffn_fn,
            scale=self.hc_ffn_scale,base=self.hc_ffn_base,norm=norm))
        y = self.mlp(y,input_ids=input_ids,already_sequence_parallel=self.use_sequence_parallel)
        return r,y,MHCMixes(pre=pre,post=post,comb=comb)

    def attention(self,x,residual,ffn_mixes,mhc_state):
        norm = self.input_layernorm
        if self.engram is not None or not _handles(self,x,residual,norm):
            return original_attention(self,x,residual,ffn_mixes,mhc_state)
        r,y,post,comb,pre = _boundary(*self._mega_mhc_args(
            x,residual,ffn_mixes,projection=self.hc_attn_fn,
            scale=self.hc_attn_scale,base=self.hc_attn_base,norm=norm))
        return r,(y,MHCMixes(pre=pre,post=post,comb=comb))

    _SAVED=(cls,original_ffn,original_attention)
    cls._forward_ffn=ffn
    cls._try_fuse_attention_input=attention
    return True


def uninstall():
    global _SAVED
    if _SAVED is None: return False
    cls,ffn,attention=_SAVED
    cls._forward_ffn,cls._try_fuse_attention_input=ffn,attention
    _SAVED=None
    return True
