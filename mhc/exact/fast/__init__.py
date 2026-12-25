"""Static variant with mixer and gamma preparation overlapped across AIVs."""
from pathlib import Path
import torch
from ... import mhc910 as m
from .. import launch as _invoke

_initialized=False


def initialize():
    global _initialized
    if not _initialized:
        m.initialize()
        if hasattr(torch.ops.lxr_mhc910_exact,'forward'):
            raise RuntimeError("Use either the dynamic probe or the static adapter per process")
        kernel=Path(__file__).resolve().parents[1] / 'build' / 'mhc910_fast.so'
        torch.ops.load_library(str(kernel))
        _initialized=True


def launch(*args,mode=204,**kwargs):
    if mode not in (204,236):
        raise ValueError("Static mHC supports mode 204 and its diagnostics")
    return _invoke(*args,mode=mode,**kwargs)


def fused_mhc(*args,mode=204,**kwargs):
    return launch(*args,mode=mode,**kwargs)[:5]
