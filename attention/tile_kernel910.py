"""Ascend-only Triton BF16 projection with pre-tiled weights."""
import torch
import triton
import triton.language as tl
from triton.language.extra.cann.extension import dot as ascend_dot

if __package__:
    from .cube910 import small_m
else:
    from cube910 import small_m


@triton.jit
def _project(X, W, Y, ROWS: tl.constexpr, GROUPS: tl.constexpr, K: tl.constexpr,
             N: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, PACK: tl.constexpr,
             M: tl.constexpr, UNROLL: tl.constexpr):
    pid = tl.program_id(0)
    group = pid // (N // BN)
    col = (pid % (N // BN)) * BN + tl.arange(0, BN)
    row = tl.arange(0, M)
    which = row * GROUPS + group
    acc = tl.zeros((M, BN), dtype=tl.float32)
    base = W + pid * BN * K
    for step in range(0, K, BK * UNROLL):
        for u in tl.static_range(UNROLL):
            k0 = step + u * BK
            kk = tl.arange(0, BK) + k0
            xp = X + which[:, None] * K + kk[None, :]
            if M == ROWS:
                x = tl.load(xp)
            else:
                x = tl.load(xp, mask=row[:, None] < ROWS, other=0.0)
            if PACK == 0:
                # A contiguous [BN,BK] read instead of BN widely strided rows.
                row_n = tl.arange(0, BN)
                wt = tl.load(base + k0 * BN + row_n[:, None] * BK + tl.arange(0, BK)[None, :])
                acc = tl.dot(x, tl.trans(wt), acc)
            elif PACK == 3:
                wt = tl.load(W + group * K * N + col[:, None] * K + kk[None, :])
                acc = tl.dot(x, tl.trans(wt), acc)
            elif PACK == 4:
                wt = tl.load(W + group * K * N + kk[:, None] * N + col[None, :])
                acc = tl.dot(x, wt, acc)
            else:
                if PACK == 1:
                    block = tl.load(base + k0 * BN + tl.arange(0, BN * BK))
                else:
                    high = tl.arange(0, BN // 16)
                    low = tl.arange(0, BK * 16)
                    block = tl.load(base + high[:, None] * (K * 16) + k0 * 16 + low[None, :])
                fractal = tl.reshape(block, (BN // 16, BK // 16, 16, 16))
                acc = ascend_dot(x, fractal, acc, format_b="fractal")
    yp = Y + which[:, None] * N + col[None, :]
    if M == ROWS:
        tl.store(yp, acc)
    else:
        tl.store(yp, acc, mask=row[:, None] < ROWS)


@triton.jit
def _stripe(X, W, Y, group, first, ROWS: tl.constexpr, GROUPS: tl.constexpr, K: tl.constexpr,
            N: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, UNROLL: tl.constexpr):
    row = tl.arange(0, ROWS) * GROUPS + group
    col = first + tl.arange(0, BN)
    acc = tl.zeros((ROWS, BN), dtype=tl.float32)
    for step in range(0, K, BK * UNROLL):
        for u in tl.static_range(UNROLL):
            kk = step + u * BK + tl.arange(0, BK)
            x = tl.load(X + row[:, None] * K + kk[None, :])
            wt = tl.load(W + group * K * N + col[:, None] * K + kk[None, :])
            acc = tl.dot(x, tl.trans(wt), acc)
    tl.store(Y + row[:, None] * N + col[None, :], acc)


@triton.jit
def _balanced(X, W, Y, ROWS: tl.constexpr, GROUPS: tl.constexpr, K: tl.constexpr,
              N: tl.constexpr, NT: tl.constexpr, LOW: tl.constexpr, WIDE: tl.constexpr,
              BK: tl.constexpr, UNROLL: tl.constexpr):
    pid = tl.program_id(0)
    group = pid // NT
    j = pid % NT
    if j < WIDE:
        _stripe(X, W, Y, group, j * (LOW + 16), ROWS, GROUPS, K, N, LOW + 16, BK, UNROLL)
    else:
        _stripe(X, W, Y, group, j * LOW + 16 * WIDE, ROWS, GROUPS, K, N, LOW, BK, UNROLL)



def project(x, w, n, tile):
    rows, g, k = x.shape
    bn, bk = tile.bn, tile.bk
    assert rows in (4, 5, 6) and x.is_contiguous() and x.dtype == torch.bfloat16
    assert w.dtype == torch.bfloat16 and w.numel() == g * k * n
    if tile.layout == "split":
        assert w.transpose(1, 2).is_contiguous() and n % 16 == 0
        width, wide = divmod(n // 16, bn)
        out = x.new_empty((rows, g, n))
        _balanced[(g * bn,)](x, w, out, ROWS=rows, GROUPS=g, K=k, N=n, NT=bn,
                             LOW=width * 16, WIDE=wide, BK=bk, UNROLL=tile.unroll)
        return out
    assert n % bn == 0 and k % (bk * max(1, tile.unroll)) == 0
    if not tile.unroll and tile.layout in ("nk", "kn"):
        return small_m(x, w, bn, bk)
    if tile.layout == "nk":
        assert w.transpose(1, 2).is_contiguous()
    else:
        assert w.is_contiguous()
    pack = {"blocked": 0, "fractal": 1, "nz": 2, "nk": 3, "kn": 4}[tile.layout]
    out = x.new_empty((rows, g, n))
    _project[(g * (n // bn),)](x, w, out, ROWS=rows, GROUPS=g, K=k, N=n,
                               BN=bn, BK=bk, PACK=pack, M=rows if tile.unroll else 16,
                               UNROLL=max(1, tile.unroll))
    return out
