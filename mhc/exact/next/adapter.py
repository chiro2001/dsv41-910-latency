"""Opt-in process-local vLLM patch for the asynchronous 910 mHC kernel."""
from ... import adapter, mhc910 as m
from . import initialize, fused_mhc

_before=None


def install():
    global _before
    if _before is not None:
        return False
    initialize()
    already_installed=adapter._SAVED is not None
    adapter.install()
    _before=(m.fused_mhc,already_installed)
    m.fused_mhc=fused_mhc
    print('mhc910 async mode 204',flush=True)
    return True


def uninstall():
    global _before
    if _before is None:
        return False
    m.fused_mhc,already_installed=_before
    _before=None
    if not already_installed:
        adapter.uninstall()
    return True
