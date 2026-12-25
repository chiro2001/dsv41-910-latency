"""Compare graph-replayed A3 small-M layouts on the same weights and inputs."""
import torch
import torch_npu

from attention910 import BF16
from bench_attention import record, timed
from verify_attention import close


def run(plan):
    d = plan.device
    t, h, g = 6, plan.heads, plan.groups
    # Each graph reads multiple distinct matrices to exceed L2 capacity.
    n = 5 if plan.tp == 2 else 3
    z = torch.randn(t, g, 4096, device=d, dtype=BF16)
    a_weights = [torch.randn(g, 1024, 4096, device=d, dtype=BF16) for _ in range(n)]
    group_list = torch.arange(1, g + 1, dtype=torch.int64, device=d) * t

    def bench(name, call, matrix, ref):
        out = call(matrix[0])
        err = close(out.cpu(), ref.cpu(), 0.0045, name)

        def chain():
            for w in matrix:
                y = call(w)
            return y

        us = timed(name, chain, depth=10, per_call=n, count=7, replays=5)
        record("layout", name=name, err=err, us=us, tp=plan.tp)
        return us

    def tbmm(w):
        return torch_npu.npu_transpose_batchmatmul(z, w, perm_x1=(1, 0, 2),
                                                  perm_x2=(0, 1, 2), perm_y=(1, 0, 2))

    def bmm(w):
        return torch.bmm(z.transpose(0, 1).contiguous(), w).transpose(0, 1).contiguous()

    def gmm(w):
        inp = z.transpose(0, 1).contiguous().view(-1, 4096)
        out = torch_npu.npu_grouped_matmul([inp], [w], group_list=group_list,
                                            split_item=3, group_type=0, group_list_type=0)[0]
        return out.view(g, t, 1024).transpose(0, 1).contiguous()

    def nz(w):
        return torch_npu.npu_format_cast(w.contiguous(), 29)

    a_kn = [w.transpose(1, 2).contiguous() for w in a_weights]
    a_nk = [w.transpose(1, 2) for w in a_weights]
    a_ref = tbmm(a_kn[0])
    for name, fn, mats in [("oa.tbmm", tbmm, a_kn), ("oa.bmm", bmm, a_kn), ("oa.bmm_t", bmm, a_nk),
                           ("oa.group", gmm, a_kn), ("oa.group_t", gmm, a_nk)]:
        bench(name, fn, mats, a_ref)
    bench("oa.tbmm_nz", tbmm, [nz(w) for w in a_kn], a_ref)
    bench("oa.group_nz", gmm, [nz(w) for w in a_kn], a_ref)
    del a_weights, a_kn, a_nk
    b_weights = [torch.randn(5120, g * 1024, device=d, dtype=BF16) for _ in range(n)]
    a = a_ref.view(t, -1)
    b_ref = a @ b_weights[0].t()
    for name, pack in [("nd", lambda w: w.t().contiguous()), ("nd_t", lambda w: w.t()),
                       ("nz", lambda w: nz(w).t()), ("nz_kn", lambda w: nz(w.t()))]:
        bench("ob." + name, lambda w: a @ w, [pack(w) for w in b_weights], b_ref)
    del b_weights
    for stage, k, m in [("qkv", 5120, 1792), ("qb", 1280, h * 512)]:
        q_weights = [torch.randint(-64, 65, (m, k), device=d, dtype=torch.int8) for _ in range(n)]
        ws = torch.full((m,), 0.0006, dtype=BF16, device=d)
        inp = plan.quant(torch.randn(t, k, dtype=BF16, device=d))
        out_ref = plan.qmm(inp, (q_weights[0].t(), ws))
        for name, pack in [("nd", lambda w: w.t().contiguous()), ("nd_t", lambda w: w.t()),
                           ("nz", lambda w: nz(w.t())), ("nz_t", lambda w: nz(w).t())]:
            bench(stage + "." + name, lambda w: plan.qmm(inp, (w, ws)),
                  [pack(w) for w in q_weights], out_ref)
