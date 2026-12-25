"""Optional BF16 Wo_A and Wo_B layout for the immutable 1214 dummy runner.

Patch only the local matrix products. AscendDSAImpl._forward_o_proj and
RowParallelLinear.forward remain responsible for output buffers and TP sums.
No weight hot reload. Optional compact NZ mode changes the weight layout
before graph capture, including for prefill.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import torch
import torch_npu

from .tiles910 import Tile


def _nd(weight):
    w = weight.detach()
    if int(torch_npu.get_npu_format(w)) not in (0, 2):
        w = torch_npu.npu_format_cast(w, 2)
    return w


def _nz(weight):
    if weight.ndim == 3:
        # Reshaping a 2-D view, or .contiguous() on a view already judged
        # contiguous, need not change the physical storage descriptor.
        # A3 TBMM requires a 5-D NZ descriptor. Allocate a fresh 3-D ND base
        # and copy logically before casting, even for previously NZ weights.
        w = torch.empty(tuple(weight.shape), device=weight.device, dtype=weight.dtype)
        w.copy_(_nd(weight))
    else:
        w = weight.detach()
    if int(torch_npu.get_npu_format(w)) != 29:
        w = torch_npu.npu_format_cast(w, 29)
    if int(torch_npu.get_npu_format(w)) != 29:
        raise RuntimeError("FRACTAL_NZ unavailable for the selected BF16 projection")
    return w


@dataclass(frozen=True)
class Options:
    mode_a: str
    mode_b: str
    rows: tuple[int, ...]
    check: bool
    compact: str

    @classmethod
    def read(cls):
        rows = tuple(map(int, os.getenv("LX_WO_ROWS", "5,6").split(",")))
        if not rows or not set(rows).issubset({4, 5, 6}):
            raise ValueError("LX_WO_ROWS accepts 4, 5 and 6")
        a = os.getenv("LX_WO_A", "cube")
        b = os.getenv("LX_WO_B", "nz")
        if b.startswith("asc:"):
            raise ValueError("asc: is available for TP2 Wo_A only")
        for mode in (a, b):
            if mode not in ("cube", "nz", "native"):
                Tile.parse(mode)
        compact = os.getenv("LX_WO_COMPACT", "0")
        if compact not in ("0", "1", "decode"):
            raise ValueError("LX_WO_COMPACT must be 0, 1 or decode")
        return cls(a, b, rows, os.getenv("LX_WO_CHECK", "0") == "1", compact)


def _tbmm(x, w):
    return torch_npu.npu_transpose_batchmatmul(
        x, w, perm_x1=(1, 0, 2), perm_x2=(0, 1, 2),
        perm_y=(1, 0, 2), batch_split_factor=1)


def _delta(key, actual, expected):
    err = ((actual.float() - expected.float()).norm() /
           expected.float().norm().clamp_min(1e-20)).item()
    print("LX_WO check", key, "rel", err, "diff", (actual != expected).float().mean().item(), flush=True)


def _compact_check(stage, weight, packed, rows, groups):
    # Avoid consuming the engine's random stream before sampling.
    for t in rows:
        shape = (t, groups, 4096) if stage == "a" else (t, groups * 1024)
        x = torch.arange(t * groups * (4096 if stage == "a" else 1024),
                         device=weight.device, dtype=torch.float32)
        x = (x * 0.2718).sin().to(torch.bfloat16).view(shape)
        fn = _tbmm if stage == "a" else torch.nn.functional.linear
        _delta(("compact", stage, t), fn(x, packed), fn(x, weight))


@torch.inference_mode()
def _bind(a, seen, opt):
    if not all(hasattr(a, n) for n in ("v41_impl", "wo_a", "wo_b", "dsa_attn")):
        return 0
    impl = a.dsa_attn.dsa_attn.impl
    if getattr(impl, "_lx_wo_bound", False):
        return 0
    wa, wb = a.wo_a.weight, a.wo_b.weight
    g = getattr(impl, "n_local_groups", 0)
    if g not in (4, 8) or wa.dtype != torch.bfloat16 or wb.dtype != torch.bfloat16:
        return 0
    if (wa.shape != (g, 4096, 1024) or wb.shape != (5120, g * 1024) or
            a.wo_a.bias is not None or a.wo_b.bias is not None or
            "LoRA" in type(a.wo_a).__name__ or
            type(a.wo_b.quant_method).__name__ != "AscendUnquantizedLinearMethod"):
        if "unsupported" not in seen:
            print("LX_WO unsupported", g, wa.shape, wb.shape, flush=True)
            seen.add("unsupported")
        return 0

    # Make private buffers only for explicitly selected nonnative layouts.
    # "compact" replaces the backing storage of the original NZ-compatible
    # parameter and leaves the module's own execution path intact.
    modes = [opt.mode_a, opt.mode_b]
    if "formats" not in seen:
        seen.add("formats")
        print("LX_WO formats", torch_npu.get_npu_format(wa), torch_npu.get_npu_format(wb),
              "groups", g, flush=True)
    if opt.compact == "1":
        for i, (stage, weight) in enumerate((("a", wa), ("b", wb))):
            if modes[i] != "nz":
                continue
            packed = _nz(weight)
            if opt.check and ("compact", stage) not in seen:
                seen.add(("compact", stage))
                _compact_check(stage, weight, packed, opt.rows, g)
            weight.data = packed
            modes[i] = "native"
    a_mode, b_mode = modes
    if a_mode.startswith("asc:") and g != 4:
        raise ValueError("asc: Wo_A requires TP2 (4 local groups)")
    tile_a = tile_b = None
    wa_t = wb_t = None
    if a_mode == "nz":
        wa_t = _nz(wa)
    elif a_mode != "native":
        tile_a = Tile.parse("nk:64x512" if a_mode == "cube" else a_mode)
        wa_t = tile_a.pack(_nd(wa))
    if b_mode == "nz":
        wb_t = _nz(wb).t()
    elif b_mode != "native":
        tile_b = Tile.parse("nk:128x256" if b_mode == "cube" else b_mode)
        wb_t = tile_b.pack(_nd(wb).t().unsqueeze(0))
    if tile_a is not None or tile_b is not None:
        from . import tile_kernel910  # resolve Triton imports before capture

    # A strided [G,K,N] view of [G,N,K] still denotes exactly the same
    # parameter. In decode-only compact mode, restore a contiguous ND
    # temporary on the cold prefill path to preserve its native reduction.
    reversible_a = opt.compact == "decode" and (
        a_mode == "nz" or (tile_a is not None and tile_a.layout in ("nk", "split", "asc")))
    reversible_b = opt.compact == "decode" and b_mode == "nz"
    if reversible_a:
        wa.data = wa_t

        def old_a(x):
            if tile_a is not None and tile_a.layout == "asc":
                return _tbmm(x, tile_a.unpack(wa_t))
            return _tbmm(x, _nd(wa).contiguous())
    else:
        old_a = impl._wo_a_bmm
    layer_b = a.wo_b
    quant = layer_b.quant_method
    orig_apply = quant.apply
    if reversible_b:
        wb.data = wb_t.t()

        def old_b(layer, x, bias=None, **kwargs):
            if layer is layer_b and not kwargs and isinstance(x, torch.Tensor):
                return torch.nn.functional.linear(x, _nd(wb), bias)
            return orig_apply(layer, x, bias, **kwargs)
    else:
        old_b = orig_apply

    def report(key, new, reference):
        if key in seen or torch.npu.is_current_stream_capturing():
            return
        seen.add(key)
        print("LX_WO active", key, a_mode, b_mode, type(quant).__name__,
              type(getattr(layer_b, "custom_op", None)).__name__,
              "reduce_results", getattr(layer_b, "reduce_results", None), flush=True)
        if opt.check:
            _delta(key, new, reference())

    def project_a(x):
        if (x.shape[0] not in opt.rows or x.shape[1:] != (g, 4096) or x.device.type != "npu" or
                x.dtype != torch.bfloat16 or not x.is_contiguous()):
            return old_a(x)
        if tile_a is not None and tile_a.layout == "asc" and (
                int(torch_npu.get_npu_format(x)) not in (0, 2) or x.data_ptr() % 32):
            return old_a(x)
        y = _tbmm(x, wa_t) if tile_a is None else tile_a.run(x, wa_t, 1024)
        report(("a", x.size(0)), y, lambda: old_a(x))
        return y

    def project_b(layer, x, bias=None, **kwargs):
        if (layer is not layer_b or bias is not None or kwargs or not isinstance(x, torch.Tensor) or
                x.device.type != "npu" or x.dtype != torch.bfloat16 or x.ndim != 2 or
                x.shape[0] not in opt.rows or x.shape[1] != g * 1024 or not x.is_contiguous()):
            return old_b(layer, x, bias, **kwargs)
        if tile_b is None:
            y = torch.mm(x, wb_t)
        else:
            y = tile_b.run(x.unsqueeze(1), wb_t, 5120)[:, 0]
        report(("b", x.size(0)), y, lambda: old_b(layer, x, bias))
        return y

    if a_mode != "native":
        impl._wo_a_bmm = project_a
    if b_mode != "native":
        quant.apply = project_b
    impl._lx_wo_bound = True
    return 1


def install():
    from vllm_ascend.worker.v2.model_runner import NPUModelRunner

    if getattr(NPUModelRunner.load_model, "_lx_wo", False):
        return
    original = NPUModelRunner.load_model
    opt = Options.read()

    @torch.inference_mode()
    def load(runner, *args, **kwargs):
        result = original(runner, *args, **kwargs)
        seen = set()
        counts = []
        for model in (runner.model, getattr(getattr(runner, "speculator", None), "model", None)):
            if model is not None:
                counts.append(sum(_bind(m, seen, opt) for m in model.modules()))
        print("LX_WO packed", counts, opt, flush=True)
        return result

    load._lx_wo = True
    NPUModelRunner.load_model = load
