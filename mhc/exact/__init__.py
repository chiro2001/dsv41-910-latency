"""Isolated 910 mHC variant matching A3 HC-pre-v3 projection and RMS reductions."""
from pathlib import Path
import torch
from .. import mhc910 as m

DEFAULT_MODE = 204
_loaded = False


def initialize():
    global _loaded
    if not _loaded:
        m.initialize()
        so=Path(__file__).resolve().parent / 'build' / 'mhc910_exact.so'
        torch.ops.load_library(str(so))
        _loaded=True


def launch(x,residual,pre,post,comb,projection,scale,base,gamma,
           norm_eps=m.NORM_EPS,hc_eps=m.HC_EPS,iterations=m.ITERS,*,mode=DEFAULT_MODE):
    return torch.ops.lxr_mhc910_exact.forward(
        x,residual,pre,post,comb,projection,scale,base,gamma,norm_eps,hc_eps,iterations,mode)


def fused_mhc(*args,mode=DEFAULT_MODE,**kwargs):
    return launch(*args,mode=mode,**kwargs)[:5]


def debug_outputs(result):
    """Return CPU copies of all five outputs, pre-RMS hidden and reciprocal std."""
    n=result[0].size(0)
    tmp=result[-1].cpu()
    offset=n*(m.K+20*32)+20*256
    end=offset+n*m.H//2
    raw=tmp[offset:end].view(torch.bfloat16).reshape(n,m.H)
    rstd=tmp[end:].reshape(n,8)[:,0]
    return *(a.cpu() for a in result[:5]),raw,rstd
