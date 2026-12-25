"""Repeat the original two-worker probe with forty boundaries per graph."""
from .micro import install as _install


def install():
    return _install(unroll=40)
