"""Bindings for the DSv4.1 A3 packed QA/WKV epilogue."""
from pathlib import Path
import torch
import torch_npu

_lut=None


def initialize():
    global _lut
    if _lut is None:
        torch.ops.load_library(str(Path(__file__).parent/'build/qkv910.so'))
        idx=torch.arange(64,dtype=torch.int32)
        flip=(2*(idx%2)-1).float()
        _lut=torch.cat([4*(idx^1),flip.view(torch.int32)]).npu()


def run(ab,q,k,c,s,cache,xy,mode):
    return torch.ops.lxr_qkv910.run(ab,q,k,c,s,_lut,cache,xy,mode)


def apply(attn,ab,cos,sin,md,mode,keep_q):
    assert attn.q_norm.variance_epsilon==attn.kv_norm.variance_epsilon==1e-20
    assert attn.nope_head_dim==448
    cache=attn.dsa_attn.swa_cache_layer.kv_cache
    if keep_q:mode=mode&~32
    bf,qi,scale=run(ab,attn.q_norm.weight,attn.kv_norm.weight,cos,sin,cache,md.slot_mapping,mode)
    if (mode&24)==24:
        qi,scale=torch_npu.npu_dynamic_quant(bf)
    return None if mode&32 else bf,qi,scale
