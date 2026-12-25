"""Active-expert A3 GMM experiments. Full-width and TP-sharded W4A8, EP1 only."""
from __future__ import annotations

import os
from pathlib import Path

import torch


def load_sparse():
    if not hasattr(torch.ops.lx_a3_sparse, "pack"):
        name = "liblx_a3_candidate.so" if os.getenv("LX_A3_CANDIDATE") == "1" else "liblx_a3_sparse.so"
        torch.ops.load_library(str(Path(__file__).resolve().parent/"a3build"/name))


def project(packed, info, xscale, weights, tile, *, split=False):
    w, sc, bias = weights
    raw = torch.ops.lx_a3_sparse.gemm(packed, info, w, sc, tile)
    return torch.ops.lx_a3_sparse.merge(raw, info, bias, xscale.view(-1), split)


def run(m, q, ids, idx, groups, scales, direct=False):
    from .fast_moe import _gmm
    mode, up, down = m.sparse
    if mode == "down":
        a, ts = m.up(q, scales, groups)
        packed, info = torch.ops.lx_a3_sparse.pack(a, ids, idx)
    else:
        packed, info = (q, groups) if direct else torch.ops.lx_a3_sparse.pack(q, ids, idx)
        packed, ts = project(packed, info, scales, m.w13, up, split=mode == "both")
    if mode == "up":
        return _gmm(packed, ts, groups, m.w2)
    return project(packed, info, ts, m.w2, down)[0]


def bind(mode, tiles):
    if mode == "0":
        return None
    if mode not in ("up", "down", "both"):
        raise ValueError("LX_A3_SPARSE must be 0, up, down or both")
    widths = [int(s) for s in tiles.split(",")]
    if len(widths) == 1:
        widths *= 2
    if len(widths) != 2 or not set(widths) <= {128, 256, 384, 512, 576, 640, 768, 1024}:
        raise ValueError("LX_A3_TILE should give one or two widths from 128, 256, 384, 512, 576, 640, 768 or 1024")
    load_sparse()
    return (mode, *widths)
