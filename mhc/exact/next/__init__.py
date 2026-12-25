"""Experimental A3 schedule. Validate on the allocated device before engine use."""
from pathlib import Path
import torch
from ... import mhc910 as m

_loaded=False


def initialize():
    global _loaded
    if not _loaded:
        m.initialize()
        binary=Path(__file__).resolve().parents[1] / 'build/next/mhc910_async.so'
        torch.ops.load_library(str(binary))
        _loaded=True


def launch(x,residual,pre,post,comb,projection,scale,base,gamma,
           norm_eps=m.NORM_EPS,hc_eps=m.HC_EPS,iterations=m.ITERS,*,mode=204):
    if mode not in (204,236):
        raise ValueError("The asynchronous schedule supports mode 204 and diagnostics only")
    return torch.ops.lxr_mhc910_async.forward(
        x,residual,pre,post,comb,projection,scale,base,gamma,norm_eps,hc_eps,iterations,mode)


def fused_mhc(*args,mode=204,**kwargs):
    return launch(*args,mode=mode,**kwargs)[:5]
