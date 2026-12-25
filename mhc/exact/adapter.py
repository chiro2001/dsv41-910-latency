"""Use LX_PATCH=mhc.exact.adapter for process-local vLLM integration."""
import os
from functools import partial
from . import DEFAULT_MODE, fused_mhc, initialize
from .. import adapter, mhc910 as m

_before = None


def install():
    global _before
    if _before is not None:
        return False
    mode=int(os.environ.get('LX_MHC910_MODE',DEFAULT_MODE))
    if not 0<=mode<256 or (mode&32):
        raise ValueError("Expected a non-diagnostic mHC mode below 256 with bit 5 clear")
    initialize()
    already_installed=adapter._SAVED is not None
    adapter.install()
    _before=(m.fused_mhc,already_installed)
    m.fused_mhc=partial(fused_mhc,mode=mode)
    print('mhc910 exact mode',mode,flush=True)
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
