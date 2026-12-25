"""Independent short-graph oracle, including rollback and distributed layout."""
import argparse
import math
from unittest.mock import patch

import attention910

import torch

from attention910 import AttentionPlan, Attention910, BF16, DraftContext, source_of


def mm(x, w):
    return (x.float() @ w.float()).bfloat16()


def rms(x, gamma):
    z = x.float()
    return ((z / (z.square().mean(-1, keepdim=True) + 1e-20).sqrt()) * gamma.float()).bfloat16()


def rotate(x, positions, yarn, inverse=False):
    base = 160000 if yarn else 10000
    f = base ** (-torch.arange(32, dtype=torch.float64) / 32)
    if yarn:
        a = math.floor(32 * math.log(65536 / (64 * math.pi), base))
        b = math.ceil(32 * math.log(65536 / (2 * math.pi), base))
        frac = ((torch.arange(32, dtype=torch.float64) - a) / (b - a)).clamp(0, 1)
        f = f * (1 - frac * (15 / 16))
    z = x.float().view(x.shape[0], -1, x.shape[-1])
    v = torch.view_as_complex(z[..., -64:].reshape(*z.shape[:-1], 32, 2).contiguous())
    phase = positions[:, None] * f * (-1 if inverse else 1)
    v = torch.view_as_real(v.to(torch.complex128) * torch.polar(torch.ones_like(phase), phase)[:, None])
    return torch.cat([z[..., :-64], v.flatten(-2)], -1).view_as(x).bfloat16()


def qmm(x, w):
    # Float32 dot products are exact for these [-64, 64] x [-127, 127] fixtures.
    qi, scale = w
    row_scale = x.float().abs().amax(-1, keepdim=True) / 127
    xv = (x.float() / row_scale.clamp_min(1e-20)).round().clamp(-127, 127)
    return ((xv @ qi.float()) * row_scale * scale.float()).bfloat16()


def attn_reference(q, chronological, long_kv, sink, start, ratio, draft):
    ys = []
    for i, query in enumerate(q):
        end = start + (5 if draft else i + 1)
        begin = max(0, start - 128 if draft else end - 128)
        keys = chronological[begin:end]
        if ratio:
            keys = torch.cat([keys, long_kv[:end // ratio]], 0)
        scores = (query.float() @ keys.float().t()) / math.sqrt(512)
        soft = torch.cat([scores, sink.float()[:, None]], -1).softmax(-1)
        ys.append(mm(soft[:, :-1].bfloat16(), keys))
    return torch.stack(ys)


def rel(x, y):
    return ((x.float() - y.float()).norm() / y.float().norm().clamp_min(1e-9)).item()


def close(x, y, bound, label):
    e = rel(x, y)
    if not e <= bound:
        raise AssertionError(f"{label} relative L2 {e:.7g} exceeds {bound:g}")
    return e


def chronological(layer, start, n):
    c = layer.swa.cpu()
    ids = torch.arange(start + n)
    return c[ids % c.shape[0]]


def verify_masks(p):
    for draft, width in ((False, 6), (True, 5)):
        for start in range(0, p.max_len - width + 1):
            seq = torch.arange(start, start + width, dtype=torch.int32)
            step = p.prepare(seq, draft=draft)
            if not draft:
                assert step.pair_slots.flatten().tolist() == list(range(start // 2, start // 2 + 3))
                assert step.pair_read.tolist() == [t % 32 for t in range(start - start % 2, start - start % 2 + 6)]
            for ratio, bias in step.masks.items():
                for row, m in enumerate(bias.squeeze(1)):
                    end = start + width if draft else start + row + 1
                    left = max(start - 128 if draft else end - 128, 0)
                    ids = [x % p.swa_cap for x in range(left, end)]
                    if ratio:
                        ids += [p.swa_cap + x for x in range(end // ratio)]
                    assert torch.where(m == 0)[0].tolist() == sorted(ids)
    print(f"All {p.max_len - 5} target and {p.max_len - 4} draft starts, windows, C1/C2 lengths and residuals passed")


def verify_native_tables():
    # Only the host-built tensors are tested here. The actual SMLA operators
    # are covered by bench_attention.py on the NPU.
    def metadata(*args, **kwargs):
        return None

    with patch.object(attention910, "_enable_custom_ops", lambda: None), patch.object(
        torch.ops._C_ascend, "npu_sparse_flash_mla_metadata", metadata, create=True
    ):
        for limit in (6, 127, 128, 129, 257, 511, 512):
            plan = AttentionPlan("cpu", max_len=limit, custom=True, backend="smla")
            for draft, width in ((False, 6), (True, 5)):
                for start in range(limit - width + 1):
                    pos = torch.arange(start, start + width)
                    step = plan.prepare(pos, draft)
                    assert step.positions.tolist() == step.slots.flatten().tolist() == pos.tolist()
                    for r, args in step.native.items():
                        end = start + width
                        assert args["seqused_ori_kv"].tolist() == [end]
                        if draft:
                            begin = max(0, start - 128)
                            assert args["ori_topk_length"].flatten().tolist() == [end - begin] * 5
                            ids = list(range(begin, end)) + [-1] * (256 - end + begin)
                            assert args["ori_sparse_indices"].squeeze(1).tolist() == [ids] * 5
                        if r:
                            assert args["seqused_cmp_kv"].tolist() == [end // r]
                            if r == 2:
                                assert args["cmp_residual_kv"].tolist() == [end % 2]
                            expected = [[*range((j+1)//r)] + [-1] * (512 - (j+1)//r) for j in pos.tolist()]
                            assert args["cmp_sparse_indices"].squeeze(1).tolist() == expected
    print("SMLA input tensors passed all starts at capacities 6, 127, 128, 129, 257, 511 and 512")


def verify_core(p, layers):
    worst = 0.0
    for layer in layers:
        layer.swa.normal_()
        if layer.ratio:
            layer.long.normal_()
        width = 5 if layer.draft else 6
        for start in (0, 1, 122, 127, 128, 142, 144, 255, 403, 505, 506):
            if start + width > p.max_len:
                continue
            q = torch.randn(width, p.heads, 512, dtype=BF16, device=p.device)
            step = p.prepare(torch.arange(start, start + width, device=p.device), draft=layer.draft)
            y = layer.attend(q, step)
            ref = attn_reference(q.cpu(), chronological(layer, start, width),
                                 layer.long.cpu() if layer.ratio else None,
                                 layer.sink.cpu(), start, layer.ratio, layer.draft)
            # Native SMLA and CPU round at different stages of the softmax.
            delta = close(y.cpu(), ref, 0.018 if p.npu else 0.0015, f"L{layer.layer_id}@{start}")
            worst = max(delta, worst)
    print(f"Attention oracle passed, worst relative L2 {worst:.7g}")


def verify_sources(p):
    for i in (2, 20):
        layer = Attention910(p, i)
        history = torch.zeros(512, 5120, dtype=BF16)
        if i == 2:
            # Starts less than six apart overwrite rejected speculation.
            starts = [0, 1, 2, 7, 11, 17, 23, 29, 32, 37, 43, 48, 53]
        else:
            starts = [0, 1, 5, 11, 12, 16, 19]
        for start in starts:
            positions = torch.arange(start, start + 6)
            x = torch.randn(6, 5120, dtype=BF16)
            history[positions] = x
            step = p.prepare(positions)
            layer.publish(x, step)
            if i == 2:
                ids = torch.arange(start // 2, start // 2 + 3)
                h = history[(ids[:, None] * 2 + torch.arange(2)).flatten()]
                value = (h.float() @ layer.fc[:, :512].contiguous()).view(3, 2, 512)
                gate = (h.float() @ layer.fc[:, 512:].contiguous()).view(3, 2, 512)
                pooled = (gate.softmax(1) * value).sum(1).bfloat16()
                pos = ids * 2
            else:
                ids, pos, pooled = positions, positions, mm(x, layer.fc)
            latent = rms(pooled, layer.comp_gamma)
            ref = rotate(latent, pos, True)
            close(layer.long[ids], ref, 0.002, f"L{i} source @ {start}")
            if p.keep_index:
                k, scale = p.index_kv[i]
                k0 = rotate(rms(mm(latent, layer.index_w), layer.index_gamma), pos, True)
                close(k[ids].float() * scale[ids].float(), k0, 0.012, f"L{i} int8 index @ {start}")
    print("C1/C2 and INT8 K publication including odd starts, ring wrap and rollback passed")


def verify_full(p):
    # Independent projection order, RoPE and grouped output projection.
    for i in (0, 3, 21, 40):
        a = Attention910(p, i)
        n = 5 if a.draft else 6
        a.swa.normal_()
        if a.ratio:
            a.long.normal_()
        x = torch.randn(n, 5120, dtype=BF16)
        pos = torch.arange(285, 285 + n)
        step = p.prepare(pos, a.draft)
        out = a(x, step)
        qa = qmm(x, (a.qkv[0][:, :1280], a.qkv[1][:1280]))
        kv = qmm(x, (a.qkv[0][:, 1280:], a.qkv[1][1280:]))
        kv = rotate(rms(kv, a.kv_gamma), pos, bool(a.ratio))
        close(a.swa[pos % p.swa_cap], kv, 0.002, f"L{i} swa")
        q = qmm(rms(qa, a.q_gamma), a.qb).view(n, p.heads, 512)
        q = rotate(q, pos, bool(a.ratio))
        attn = attn_reference(q, chronological(a, 285, n), a.long, a.sink, 285, a.ratio, a.draft)
        z = rotate(attn, pos, bool(a.ratio), True).view(n, p.groups, 4096)
        ref = mm(torch.cat([mm(z[:, g], a.oa[g]) for g in range(p.groups)], -1), a.ob)
        print(f"L{i} projected output relative L2 {close(out, ref, 0.009, 'full'):.7g}")


def verify_draft(p):
    layers = [Attention910(p, i) for i in (40, 41, 42)]
    shared = DraftContext(layers)
    x = torch.randn(6, 5120, device=p.device, dtype=BF16)
    pos = torch.tensor([141, 142, 143, 144, -1, -1], device=p.device)
    shared(x, pos)
    for a in layers:
        w, s = a.context_wkv
        ref = qmm(x.cpu()[:4], (w.t().cpu(), s.cpu()))
        ref = rotate(rms(ref, a.kv_gamma.cpu()), pos.cpu()[:4], False)
        expected = torch.zeros_like(a.swa, device="cpu")
        expected[pos.cpu()[:4] % p.swa_cap] = ref
        close(a.swa.cpu(), expected, 0.015 if p.npu else 0.002, "context writes")
    print("Draft merged WKV and invalid-row isolation passed")


def verify_prefix(p):
    a = Attention910(p, 2)
    x = torch.randn(151, 5120, dtype=BF16)
    a.prefill_kv(x[:145])
    a.project(x[145:], p.prepare(torch.arange(145, 151)))
    a.publish(x[145:], p.prepare(torch.arange(145, 151)))
    window, compressed, ring = a.swa.clone(), a.long.clone(), a.ring.clone()
    a.prefill_kv(x)
    close(a.swa, window, 0.001, "prefix SWA")
    close(a.long[:75], compressed[:75], 0.002, "prefix C2")
    close(a.ring, ring, 1e-5, "prefix ring")
    print("Prefix + odd-start decode agrees with independently populated 151-token history")


def verify_tp(p):
    rank1 = AttentionPlan("cpu", tp=2, rank=1)
    a, b = Attention910(p, 2), Attention910(rank1, 2)
    assert torch.equal(a.qkv[0], b.qkv[0]) and torch.equal(a.fc, b.fc)
    assert not torch.equal(a.qb[0], b.qb[0]) and not torch.equal(a.oa, b.oa)
    z = torch.randn(6, 64, 512, dtype=BF16)
    s = p.prepare(torch.arange(10, 16))
    z0, z1 = z.chunk(2, dim=1)
    y = a.output(z0.clone(), s).float() + b.output(z1.clone(), s).float()
    ref = rotate(z, s.positions, True, True).view(6, 8, 4096)
    wa = torch.cat((a.oa, b.oa), 0)
    wb = torch.cat((a.ob, b.ob), 0)
    whole = mm(torch.cat([mm(ref[:, g], wa[g]) for g in range(8)], 1), wb)
    print(f"TP2 merged O projection relative L2 {close(y, whole, 0.005, 'tp'):.7g}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--backend", default="auto")
    ap.add_argument("--tp", type=int, default=2)
    args = ap.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(731)
    if args.device != "cpu":
        import torch_npu
        torch.npu.set_device(args.device)
    p = AttentionPlan(args.device, tp=args.tp, keep_index=True, backend=args.backend)
    if not p.npu:
        assert all(source_of(i) == (2, src) for src in (2, 8, 14) for i in range(src, src + 6))
        assert all(source_of(i) == (1, 20) for i in range(20, 40))
        verify_masks(p)
        verify_native_tables()
        verify_sources(p)
        verify_prefix(p)
        verify_full(p)
        if p.tp == 2:
            verify_tp(p)
    verify_core(p, (Attention910(p, i) for i in (0, 2, 20, 40)))
    verify_draft(p)
    print("PASS")


if __name__ == "__main__":
    with torch.inference_mode():
        main()
