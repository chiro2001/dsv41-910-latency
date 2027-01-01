"""A3 只读原生 QLI 的独立合成回放。仅供已获授权的单路设备诊断。"""
import argparse
import json
import statistics
from qli_plan import (CHUNKS, TOPK, TP, HEADS, WIDTH, CANDIDATES, gathered_bytes,
                      post_ranges, require, split)


def cases(suite, rows):
    """end 为本批末尾的未压缩长度，奇数保留 C2 未闭合尾部。"""
    lengths = {'quick': (8192, 16385), 'long': (131072, 524287, 524288)}
    for end in lengths[suite]:
        for r in (2, 1):
            for style in ('random', 'repeated'):
                yield end, rows, r, style


def make_inputs(torch, end, n, ratio, style, seed, device):
    """原生 13 组的单平面页跨度，非顺序页号，INT8 键与 FP16 比例共用同一分配。"""
    gen = torch.Generator(device='cpu')
    gen.manual_seed(seed)

    def quant(*shape):
        return torch.randint(-100, 101, shape, generator=gen, dtype=torch.int8)

    def sf(*shape):
        return (0.001 + torch.rand(shape, generator=gen) / 64).half()

    pages = (end + 127) // 128
    block = 128 // ratio
    pitch = 131072 if ratio == 2 else 147712
    # 全部是独立合成输入，最大单平面占用约 578 MiB。
    raw = torch.empty((pages, pitch), dtype=torch.uint8, device=device)
    key = raw.view(torch.int8).as_strided((pages, block, 1, WIDTH),
                                         (pitch, WIDTH, WIDTH, 1), block * 1024)
    scale = raw.view(torch.float16).as_strided((pages, block, 1),
                                               (pitch // 2, 1, 1), block * (1024 + WIDTH) // 2)
    if style == 'repeated':
        labels = quant(64, 1, WIDTH)
        keys = labels.repeat((pages * block) // 64, 1, 1).view(pages, block, 1, WIDTH)
        scales = torch.full((pages, block, 1), 1.0 / 64, dtype=torch.float16)
    else:
        keys = quant(pages, block, 1, WIDTH)
        scales = sf(pages, block, 1)
    key.copy_(keys.to(device))
    scale.copy_(scales.to(device))
    q = quant(n, HEADS, WIDTH).to(device)
    qw = (torch.randn(n, HEADS, generator=gen) / 64).half().to(device)
    qs = sf(n, HEADS).to(device)
    order = torch.randperm(pages, generator=gen).to(dtype=torch.int32)
    # 表保留部署的请求上限及额外空页列，仅填入真实逻辑页。
    table = torch.zeros((1, (525440 + 127) // 128), dtype=torch.int32)
    table[0, :pages] = order
    pos = torch.arange(end - n, end, dtype=torch.int64, device=device)
    return (q, key, qw, qs, scale, table.to(device)), pos


def launch(torch, data, part, *, schedule=None):
    """每片重建因果描述和 QLI 原生计划，保留完整页表。"""
    q, key, weight, scale, key_scale, table = data
    s = slice(part.first, part.stop)
    device = q.device
    ops = torch.ops._C_ascend
    def vec(*values):
        return torch.tensor(values, dtype=torch.int32, device=device)
    params = dict(cu_seqlens_q=vec(0, part.rows), seqused_k=vec(part.keys),
                  cmp_residual_k=vec(part.residual) if part.ratio == 2 else None,
                  max_seqlen_q=part.rows, layout_q='TND', layout_k='PA_BBND',
                  mask_mode=3, cmp_ratio=part.ratio)

    def run():
        meta = schedule if schedule is not None else ops.npu_quant_lightning_indexer_v2_metadata(
            HEADS, 1, WIDTH, TOPK, 2, batch_size=1, max_seqlen_k=part.keys, **params)
        out, _, blocks, lengths = ops.npu_quant_lightning_indexer_v3(
            q[s], key, weight[s], scale[s], key_scale, TOPK, 2,
            block_table=table, metadata=meta, candidate_topk_index=None, candidate_block_length=None,
            candidate_mode=3 if part.ratio == 2 else 1, candidate_topk_blocks=CANDIDATES,
            candidate_block_size=8, **params)
        return (out,) if part.ratio == 2 else (out, blocks, lengths)
    return run


def post_call(torch, prepare, selected, positions, ratio, segments):
    """两路使用同一份完整原生输出。指定相同的 indices_output/lengths_output ABI。"""
    n = len(positions)
    selected = selected.squeeze(1)
    require(selected.shape == (n, TOPK) and selected.dtype == torch.int32, '原生 TopK 形状有变')
    out = torch.empty_like(selected, memory_format=torch.contiguous_format)
    counts = torch.empty((n, 1), dtype=torch.int32, device=selected.device)
    def run():
        for a, b in segments:
            prepare(selected[a:b], positions[a:b], ratio, indices_output=out[a:b], lengths_output=counts[a:b])
        return out, counts
    return run


def diff(torch, x, y):
    require(len(x) == len(y), '结果数量不同')
    changes = []
    for a, b in zip(x, y):
        require(a.shape == b.shape and a.dtype == b.dtype == torch.int32, '结果的尺寸或类型不同')
        left, right = a.cpu(), b.cpu()
        changed = left.ne(right).reshape(left.shape[0], -1)
        changes.append([int(changed.sum()), int(changed.any(dim=1).sum())])
    return changes


def validate(torch, native, canonical, positions, ratio):
    n = len(positions)
    require(native[0].shape == (n, 1, TOPK), 'TopK 形状变化')
    ordered, counts = [x.cpu() for x in canonical]
    pos = positions.cpu()
    visible = (pos + 1) // ratio
    actual = (ordered >= 0).sum(1)
    require(torch.equal(actual, counts.reshape(-1).long()), '可见索引计数不符')
    require(bool(((actual > 0) == (visible > 0)).all()) and bool((actual <= visible).all()), '计数越界')
    good = ordered >= 0
    require(not bool((good & (ordered >= visible[:, None])).any()), '未来位置泄漏')
    require(torch.equal(good, torch.arange(TOPK)[None, :] < actual[:, None]), '填充位置错误')
    require(not bool(((ordered[:, 1:] <= ordered[:, :-1]) & good[:, 1:]).any()), '有效索引重复或逆序')
    if ratio == 1:
        _, cand, lengths = native
        require(cand.shape == (n, 1, CANDIDATES) and lengths.numel() == n, '候选表形状变化')
        lengths = lengths.cpu().reshape(-1).long()
        upper = (visible + 7) // 8
        require(torch.equal(lengths, upper.clamp_max(CANDIDATES)), '候选长度不符')
        slots = torch.arange(CANDIDATES)[None, :] < lengths[:, None]
        ids = cand.cpu().squeeze(1)
        require(not bool((slots & ((ids < 0) | (ids >= upper[:, None]))).any()), '候选页越界')


def measure(torch, calls, rounds):
    """同一设备按正逆序交替测独立调用。传输、拼接和模型其余部分均不在窗口内。"""
    if rounds == 0:
        return []
    for call in calls:
        call()
    torch.npu.synchronize()
    samples = [[] for _ in calls]
    markers = []
    for i in range(rounds):
        order = list(range(len(calls)))
        if i % 2:
            order.reverse()
        for j in order:
            a, b = (torch.npu.Event(enable_timing=True) for _ in range(2))
            a.record()
            calls[j]()
            b.record()
            markers.append((a, b, j))
    torch.npu.synchronize()
    for a, b, j in markers:
        samples[j].append(a.elapsed_time(b) * 1000)
    return [round(statistics.median(s), 3) for s in samples]


def audit(torch, prepare, data, positions, end, n, ratio, rounds):
    base, = split(end - n, n, ratio, ranks=1)
    parts = split(end - n, n, ratio)
    full = launch(torch, data, base)
    sliced = [launch(torch, data, t) for t in parts]
    original = full()
    joined = tuple(torch.cat(pieces, dim=0) for pieces in zip(*(call() for call in sliced)))
    ref = post_call(torch, prepare, original[0], positions, ratio, [(0, n)])
    small = post_call(torch, prepare, original[0], positions, ratio, post_ranges(n))
    sliced_post = post_call(torch, prepare, joined[0], positions, ratio, [(0, n)])
    baseline = ref()
    validate(torch, original, baseline, positions, ratio)
    raw = diff(torch, original, joined)
    final = diff(torch, baseline, sliced_post())
    post = diff(torch, baseline, small())
    ok = not any(a for a, _ in raw + final)
    post_ok = not any(a for a, _ in post)
    qli_times = measure(torch, [full, *sliced], rounds) if ok else []
    post_times = measure(torch, [ref, small], rounds) if post_ok else []
    # 测量后再对同一帧核验一次，不能让一次性匹配掩盖不稳定的并列项。
    if rounds:
        if ok:
            repeated = tuple(torch.cat(pieces, dim=0) for pieces in zip(*(call() for call in sliced)))
            require(not any(a for a, _ in diff(torch, original, repeated) + diff(torch, original, full())),
                    '重复调用原始结果出现漂移')
        if post_ok:
            require(not any(a for a, _ in diff(torch, ref(), small())), '后处理复测不同')
    return dict(raw_diff=raw, ordered_diff=final, post_diff=post, qli_exact=ok, post_exact=post_ok,
                qli_us=qli_times, post_us=post_times, receive_per_rank=gathered_bytes(n, ratio))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite', choices=['quick', 'long'], default='quick')
    parser.add_argument('--rows', type=int, choices=CHUNKS, default=2048)
    parser.add_argument('--rounds', type=int, choices=[0, 4, 8], default=0)
    parser.add_argument('--seed', type=int, default=1017)
    parser.add_argument('--c2-only', action='store_true')
    args = parser.parse_args()
    import torch
    import torch_npu
    from vllm_ascend.utils import enable_custom_op
    from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton
    from vllm_ascend.ops.triton.prepare_indexer_indices import prepare_indexer_indices
    require(torch.npu.device_count() == 1, '单设备诊断只允许一张可见卡')
    torch.npu.set_device(0)
    torch.npu.config.allow_internal_format = True
    torch.set_num_threads(2)
    enable_custom_op()
    init_device_properties_triton()
    good = True
    with torch.inference_mode():
        for end, n, ratio, style in cases(args.suite, args.rows):
            if args.c2_only and ratio != 2:
                continue
            data, pos = make_inputs(torch, end, n, ratio, style, args.seed, 'npu:0')
            result = audit(torch, prepare_indexer_indices, data, pos, end, n, ratio, args.rounds)
            print(json.dumps(dict(end=end, rows=n, ratio=ratio, style=style, seed=args.seed,
                                  rounds=args.rounds, **result)), flush=True)
            good &= result['qli_exact'] and result['post_exact']
            del data, pos
    torch.npu.synchronize()
    return int(not good)


if __name__ == '__main__':
    raise SystemExit(main())
