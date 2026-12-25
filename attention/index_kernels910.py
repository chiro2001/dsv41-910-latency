"""Fixed [6,32,128] A3 index-query prologue and chronological Top-512."""
import torch
import triton
import triton.language as tl


@triton.jit
def _query128(Query, Head, Cos, Sin, Out, Scales, Weights, CS: tl.constexpr, SS: tl.constexpr,
              ROPE: tl.constexpr):
    # 16 FP16 scales per core. Each 32-byte segment has one writer.
    pid = tl.program_id(0)
    token = pid // 2
    r = pid * 16 + tl.arange(0, 16)
    c = tl.arange(0, 64)
    addr = r[:, None] * 128 + c[None, :]
    left = tl.load(Query + addr).to(tl.float32)
    right = tl.load(Query + addr + 64).to(tl.float32)
    if ROPE:
        cos = tl.load(Cos + token * CS + c).to(tl.float32)
        sin = tl.load(Sin + token * SS + c).to(tl.float32)
        partner = tl.gather(tl.reshape(right, (1024,)), tl.arange(0, 1024) ^ 1, 0)
        signed = tl.where((c & 1) == 0, -sin, sin)
        rotated = right * cos[None, :] + tl.reshape(partner, (16, 64)) * signed[None, :]
        right = rotated.to(tl.bfloat16).to(tl.float32)
    # QLI uses the rounded half scale even during quantization.
    peak = tl.maximum(tl.max(tl.abs(left), 1), tl.max(tl.abs(right), 1))
    scale = tl.div_rn(peak, 127.0).to(tl.float16).to(tl.float32)
    scale = tl.maximum(scale, 5.960464477539063e-08)
    lo = tl.extra.cann.libdevice.nearbyint(tl.div_rn(left, scale[:, None]))
    hi = tl.extra.cann.libdevice.nearbyint(tl.div_rn(right, scale[:, None]))
    tl.store(Out + addr, tl.minimum(127.0, tl.maximum(-127.0, lo)).to(tl.int8))
    tl.store(Out + addr + 64, tl.minimum(127.0, tl.maximum(-127.0, hi)).to(tl.int8))
    tl.store(Scales + r, scale.to(tl.float16))
    raw = tl.load(Head + r).to(tl.float32)
    tl.store(Weights + r, (raw * 0.015625).to(tl.float16))


def query128(query, head, cos, sin, rope=True):
    assert query.shape == (6, 32, 128) and query.dtype == torch.bfloat16 and query.is_contiguous()
    assert head.shape == (6, 32) and head.is_contiguous() and head.dtype == query.dtype
    for item in (cos, sin):
        assert item.shape[0] >= 6 and item.size(-1) == 64 and item.stride(-1) == 1
    q = torch.empty_like(query, dtype=torch.int8)
    scales = torch.empty_like(head, dtype=torch.float16)
    weights = torch.empty_like(scales)
    _query128[(12,)](query, head, cos, sin, q, scales, weights, cos.stride(0), sin.stride(0), rope)
    return q, scales, weights


@triton.jit
def _ordered(Sel, Positions, Out, Lengths, RATIO: tl.constexpr, HAS_SEL: tl.constexpr,
             HAS_LENGTHS: tl.constexpr):
    i = tl.program_id(0)
    col = tl.arange(0, 512)
    pos = tl.load(Positions + i).to(tl.int32)
    visible = (pos + 1) // RATIO
    if HAS_SEL:
        value = tl.load(Sel + i * 512 + col)
        valid = (value >= 0) & (value < visible)
        # encode [0,8192] as positive, normal, monotonically increasing floats.
        key = (tl.where(valid, value, 8192) + 1065353216).to(tl.float32, bitcast=True)
        key = tl.extra.cann.extension.sort(tl.reshape(key, (1, 512)), dim=1, descending=False)
        ids = tl.reshape(key, (512,)).to(tl.int32, bitcast=True) - 1065353216
        ids = tl.where(ids == 8192, -1, ids)
        if HAS_LENGTHS:
            tl.store(Lengths + i, tl.sum(valid.to(tl.int32), 0))
    else:
        ids = tl.where(col < visible, col, -1)
        if HAS_LENGTHS:
            tl.store(Lengths + i, tl.maximum(0, tl.minimum(512, visible)))
    tl.store(Out + i * 512 + col, ids)


def ordered(selected, positions, ratio, out=None, lengths=None):
    assert positions.shape == (6,) and positions.is_contiguous()
    assert positions.dtype in (torch.int32, torch.int64) and ratio in (1, 2)
    if out is None:
        out = positions.new_empty((6, 512), dtype=torch.int32)
    assert out.dtype == torch.int32 and out.shape == (6, 512) and out.is_contiguous()
    if selected is not None:
        assert selected.shape == out.shape and selected.is_contiguous() and selected.dtype == out.dtype
    if lengths is not None:
        assert lengths.is_contiguous() and lengths.numel() == 6 and lengths.dtype == torch.int32
    _ordered[(6,)](out if selected is None else selected, positions, out, out if lengths is None else lengths,
                   ratio, selected is not None, lengths is not None, multibuffer=False, unit_flag=False)
    return out
