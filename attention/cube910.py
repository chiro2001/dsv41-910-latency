"""Small-M BF16 projection candidates for layout experiments on Ascend."""
import torch
import triton
import triton.language as tl


@triton.jit
def _small_m(X, W, Y, ROWS: tl.constexpr, GROUPS: tl.constexpr,
             K: tl.constexpr, N: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
             TRANSPOSED: tl.constexpr):
    pid = tl.program_id(0)
    group = pid // (N // BN)
    col = (pid % (N // BN)) * BN + tl.arange(0, BN)
    row = tl.arange(0, 16)
    which = row * GROUPS + group
    acc = tl.zeros((16, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        kk = tl.arange(0, BK) + k0
        x = tl.load(X + which[:, None] * K + kk[None, :], mask=row[:, None] < ROWS, other=0.0)
        if TRANSPOSED:
            wt = tl.load(W + group * K * N + kk[:, None] + col[None, :] * K)
        else:
            wt = tl.load(W + group * K * N + kk[:, None] * N + col[None, :])
        acc = tl.dot(x, wt, acc)
    tl.store(Y + which[:, None] * N + col[None, :], acc, mask=row[:, None] < ROWS)


def small_m(x, w, bn=128, bk=256):
    t, g, k = x.shape
    n = w.shape[-1]
    assert x.is_contiguous() and w.shape == (g, k, n)
    assert w.is_contiguous() or w.transpose(1, 2).is_contiguous()
    assert k % bk == n % bn == 0 and t <= 16
    out = x.new_empty((t, g, n))
    _small_m[(g * (n // bn),)](x, w, out, ROWS=t, GROUPS=g, K=k, N=n, BN=bn, BK=bk,
                                 TRANSPOSED=w.stride(-2) == 1)
    return out


def experiment(plan):
    import torch_npu
    from bench_attention import timed
    from verify_attention import close

    d = plan.device
    g = plan.groups
    for name, ng, k, n in (("oa", g, 4096, 1024), ("ob", 1, g * 1024, 5120)):
        x = torch.randn(6, ng, k, dtype=torch.bfloat16, device=d)
        raws = [torch.randn(ng, n, k, dtype=torch.bfloat16, device=d) for _ in range(4)]
        kn = [w.transpose(1, 2).contiguous() for w in raws]
        nk = [w.transpose(1, 2) for w in raws]

        def base(w):
            if ng == 1:
                return (x[:, 0] @ w[0]).view(6, 1, n)
            return torch_npu.npu_transpose_batchmatmul(x, w, perm_x1=(1, 0, 2), perm_y=(1, 0, 2))

        reference = base(kn[0])

        def bench(tag, fn, ws):
            def chain():
                for w in ws:
                    out = fn(w)
                return out
            y = fn(ws[0])
            print("delta", tag, close(y.cpu(), reference.cpu(), 0.0045, tag), flush=True)
            timed(tag, chain, depth=10, per_call=4, count=5, replays=5)

        bench(name + ".base", base, kn)
        for label, ws in (("kn", kn), ("nk", nk)):
            for bn, bk in ((128, 256), (64, 512)):
                bench(f"{name}.{label}.{bn}x{bk}", lambda w: small_m(x, w, bn, bk), ws)
