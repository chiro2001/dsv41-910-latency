"""Optional Ascend Triton kernels for fixed T and the V4.1 short request."""
import torch
import triton
import triton.language as tl
from triton.language.extra.cann.extension import extract_slice, insert_slice


@triton.jit
def _rope_store(V, Gain, Cos, Sin, Cache, Slots, row):
    cols = tl.arange(0, 512)
    value = V.to(tl.float32)
    gain = tl.load(Gain + cols).to(tl.float32)
    inv = tl.rsqrt(tl.sum(value * value, 0) * (1.0 / 512.0) + 1e-20)
    norm = (value * inv * gain).to(tl.bfloat16).to(tl.float32)
    tail = extract_slice(norm, offsets=(448,), sizes=(64,), strides=(1,))
    idx = tl.arange(0, 64)
    partner = tl.gather(tail, idx ^ 1, 0)
    sign = tl.where((idx & 1) == 0, -1.0, 1.0)
    c = tl.load(Cos + row * 64 + idx)
    s = tl.load(Sin + row * 64 + idx)
    rotated = tail * c + partner * (s * sign)
    out = insert_slice(norm, rotated, offsets=(448,), sizes=(64,), strides=(1,))
    slot = tl.load(Slots + row).to(tl.int32)
    tl.store(Cache + slot * 512 + cols, out.to(tl.bfloat16))


@triton.jit
def _split_norm(Packed, QGain, KVGain, Cos, Sin, Cache, Slots, Q, Scale, SEPARATE: tl.constexpr):
    row = tl.program_id(0)
    idx = tl.arange(0, 2048)
    x = tl.load(Packed + row * 1792 + idx, mask=idx < 1280, other=0).to(tl.float32)
    g = tl.load(QGain + idx, mask=idx < 1280, other=0).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, 0) * (1.0 / 1280.0) + 1e-20)
    q = (x * inv * g).to(tl.bfloat16).to(tl.float32)
    if SEPARATE:
        tl.store(Q + row * 1280 + idx, q.to(tl.bfloat16), mask=idx < 1280)
    else:
        scale = tl.maximum(tl.max(tl.abs(q), 0) * (1.0 / 127.0), 1.0e-20)
        quantized = tl.extra.cann.libdevice.nearbyint(q / scale)
        tl.store(Q + row * 1280 + idx, tl.maximum(-127.0, tl.minimum(127.0, quantized)).to(tl.int8), mask=idx < 1280)
        tl.store(Scale + row, scale)
    kv = tl.load(Packed + row * 1792 + 1280 + tl.arange(0, 512))
    _rope_store(kv, KVGain, Cos, Sin, Cache, Slots, row)


def split_norm(packed, q_gamma, kv_gamma, rope, cache, slots, separate=False):
    t = packed.shape[0]
    q = packed.new_empty((t, 1280), dtype=torch.bfloat16 if separate else torch.int8)
    scale = packed.new_empty((t,), dtype=torch.float32)
    _split_norm[(t,)](packed, q_gamma, kv_gamma, rope[0], rope[1], cache, slots, q, scale, SEPARATE=separate)
    if separate:
        import torch_npu
        return torch_npu.npu_dynamic_quant(q, dst_type=torch.int8)
    return q, scale


@triton.jit
def _publish_c1(X, Gain, Cos, Sin, Cache, Slots, STRIDE: tl.constexpr, OFFSET: tl.constexpr):
    row = tl.program_id(0)
    x = tl.load(X + row * STRIDE + OFFSET + tl.arange(0, 512))
    _rope_store(x, Gain, Cos, Sin, Cache, Slots, row)


def publish_c1(x, gamma, rope, cache, slots, offset=0):
    _publish_c1[(x.shape[0],)](x, gamma, rope[0], rope[1], cache, slots,
                             STRIDE=x.stride(0), OFFSET=offset)


@triton.jit
def _publish_c2(X, Gain, Cos, Sin, Ring, Cache, Slots, Pos):
    row = tl.program_id(0)
    first = tl.load(Pos).to(tl.int32)
    cols = tl.arange(0, 512)
    pair_begin = row * 2 - first % 2
    # Only the first pair of an odd start can need the old ring. The old
    # predecessor is always distinct from the next six write locations.
    left = tl.maximum(pair_begin, 0)
    right = pair_begin + 1
    lv = tl.load(X + left * 1024 + cols)
    ls = tl.load(X + left * 1024 + 512 + cols)
    rv = tl.load(X + right * 1024 + cols)
    rs = tl.load(X + right * 1024 + 512 + cols)
    pred = (first + 31) % 32
    lv = tl.where(pair_begin < 0, tl.load(Ring + pred * 1024 + cols), lv)
    ls = tl.where(pair_begin < 0, tl.load(Ring + pred * 1024 + 512 + cols), ls)
    maximum = tl.maximum(ls, rs)
    a = tl.exp(ls - maximum)
    b = tl.exp(rs - maximum)
    pooled = ((a * lv + b * rv) / (a + b)).to(tl.bfloat16)
    _rope_store(pooled, Gain, Cos, Sin, Cache, Slots, row)
    for diff in tl.static_range(2):
        inp = row * 2 + diff
        dst = (first + inp) % 32
        idx = tl.arange(0, 1024)
        tl.store(Ring + dst * 1024 + idx, tl.load(X + inp * 1024 + idx))


def publish_c2(x, gamma, ring, cache, step):
    rope = step.pair_rope
    _publish_c2[(3,)](x, gamma, rope[0], rope[1], ring, cache, step.pair_slots, step.positions)


@triton.jit
def _sink_softmax(Scores, Bias, Sink, Prob, HEADS: tl.constexpr, WIDTH: tl.constexpr,
                  BLOCK: tl.constexpr, ROWS: tl.constexpr, DRAFT: tl.constexpr):
    pid = tl.program_id(0)
    row = pid * ROWS + tl.arange(0, ROWS)
    token = (pid * ROWS) // HEADS
    k = tl.arange(0, BLOCK)
    i = row[:, None] * WIDTH + k[None, :]
    val = tl.load(Scores + i, mask=k[None, :] < WIDTH, other=0.0)
    if DRAFT:
        bias = tl.load(Bias + k, mask=k < WIDTH, other=-float("inf"))
    else:
        bias = tl.load(Bias + token * WIDTH + k, mask=k < WIDTH, other=-float("inf"))
    s = tl.load(Sink + row % HEADS)
    val = val * 0.04419417382415922 + bias[None, :]
    mx = tl.maximum(tl.max(val, 1), s)
    e = tl.exp(val - mx[:, None])
    total = tl.sum(e, 1) + tl.exp(s - mx)
    out = e / total[:, None]
    tl.store(Prob + i, out.to(tl.bfloat16), mask=k[None, :] < WIDTH)


def sink_softmax(scores, mask, sink):
    t, h, w = scores.shape
    prob = scores.new_empty((t * h, w), dtype=torch.bfloat16)
    m = min(h, 8 if w <= 512 else 4)
    _sink_softmax[(t * h // m,)](scores, mask, sink, prob, HEADS=h, WIDTH=w,
                                  BLOCK=triton.next_power_of_2(w), ROWS=m, DRAFT=t == 5)
    return prob
