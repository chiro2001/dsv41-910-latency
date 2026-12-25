"""Experimental 24-core L1 double-buffered A3 INT4 GEMM for TP=2 only."""
import os
from pathlib import Path

import torch

from . import a3_sparse


def load():
    if not hasattr(torch.ops.lx_a3_stream, "gemm"):
        root = Path(__file__).resolve().parent
        torch.ops.load_library(str(root/"a3streambuild"/"liblx_a3_stream.so"))


def initialize():
    """Load the stream library once per process, outside capture."""
    load()


def gemm(bits, info, w, sc, width, schedule=0):
    """Raw TP2 A3 product. Return the same FP16 matrix as lx_a3_sparse.gemm."""
    return torch.ops.lx_a3_stream.gemm(bits, info, w, sc, width, schedule)


def _launch(spec, bits, tags, weights):
    w, sc, _ = weights
    tile, _, schedule = spec.partition(":")
    tile = int(tile)
    if tile < 0:
        return torch.ops.lx_a3_sparse.gemm(bits, tags, w, sc, -tile)
    return gemm(bits, tags, w, sc, tile, int(schedule or "0"))


def bind(spec="384,1024", draft=None):
    up, down = spec.split(",")
    d_up, d_down = (draft or spec).split(",")

    def project(bits, tags, scales, weights, tile, *, split=False):
        w, sc, bias = weights
        k, n = w.size(1), w.size(2)*8
        pair = (d_up, d_down) if bits.size(0) == 15 else (up, down)
        if (k, n) in ((5120, 2304), (1152, 5120)):
            raw = _launch(pair[0 if k == 5120 else 1], bits, tags, weights)
        else:
            raw = torch.ops.lx_a3_sparse.gemm(bits, tags, w, sc, tile)
        return torch.ops.lx_a3_sparse.merge(raw, tags, bias, scales.view(-1), split)

    return project


def pace(m, x, spec, draft=None):
    """Wait for the routed pack before enqueueing shared dequant and down."""
    import torch_npu as n
    here, other = torch.npu.current_stream(), m.stream
    other.wait_stream(here)
    with torch.npu.stream(other):
        x8, sx = n.npu_dynamic_quant(x)
        raw_shared = n.npu_quant_matmul(x8, *m.s13, output_dtype=torch.int32)
    p, ids = m.route(x)
    q, idx, _, scales = n.npu_moe_init_routing_v2(
        x, ids, active_num=ids.numel(), expert_num=m.e,
        expert_tokens_num_type=1, expert_tokens_num_flag=True,
        active_expert_range=[0,m.e], quant_mode=1)
    op = torch.ops.lx_a3_sparse
    bits, info = op.pack(q, ids, idx)
    other.wait_stream(here)
    selected = draft if draft and x.size(0) == 5 else spec
    up, down = selected.split(",")
    raw = _launch(up, bits, info, m.w13)
    with torch.npu.stream(other):
        act, ts = torch.ops._C_ascend.npu_dequant_swiglu_quant(
            x=raw_shared, weight_scale=m.s13_fp, activation_scale=sx,
            activate_left=True, quant_mode=1, swiglu_mode=1, clamp_limit=10.)
    second, sc = op.merge(raw, info, m.w13[2], scales.view(-1), True)
    with torch.npu.stream(other):
        shared = n.npu_quant_matmul(act, *m.s2, pertoken_scale=ts, output_dtype=torch.bfloat16)
    y = _launch(down, second, info, m.w2)
    out, _ = op.merge(y, info, m.w2[2], sc.view(-1), False)
    routed = n.npu_moe_token_unpermute(out, idx.abs(), probs=p.bfloat16())
    here.wait_stream(other)
    if hasattr(m, "runner"):
        return m.runner._maybe_fused_muls_add(shared, routed)
    return routed+shared


def install():
    from . import a3_adapter
    os.environ.setdefault("LX_A3_CANDIDATE", "1")
    os.environ.setdefault("LX_A3_STAGE", "native")
    os.environ.setdefault("LX_A3_SPARSE", "both")
    os.environ.setdefault("LX_A3_TILE", "384,1024")
    load()
    spec = os.getenv("LX_STREAM", "384:2,1024:4")
    draft = os.getenv("LX_STREAM_DRAFT")
    a3_sparse.project = bind(spec, draft)
    ordered = os.getenv("LX_STREAM_PACE", "1") == "1"
    original = a3_adapter.run

    def run(m, x, stage="both"):
        if (stage == "native" and m.stream is not None and m.fused_shared and m.sparse
                and m.sparse[0] == "both" and m.w2[0].size(1) == 1152):
            return pace(m, x, spec, draft)
        return original(m, x, stage)

    if ordered:
        a3_adapter.run = run
    print("LX_STREAM", spec, "draft", draft or spec, "ordered", ordered, flush=True)
    a3_adapter.install()
