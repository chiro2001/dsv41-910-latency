"""拒绝采样之后的 BS1、K5 输入准备和草稿链 CPU 参考。"""
from dataclasses import dataclass

import numpy as np


VOCAB = 129280


def _integer(x):
    return isinstance(x, (int, np.integer)) and not isinstance(x, bool)


@dataclass(frozen=True)
class DraftInput:
    ids: np.ndarray
    context_positions: np.ndarray
    context_slots: np.ndarray
    query_positions: np.ndarray
    query_slots: np.ndarray
    sample_positions: np.ndarray
    length: int
    seed: int
    temperature: float


def prepare(target_positions, draft, sampled, rejected, blocks, seed, temperature,
            *, mask_id=128799, stride=128):
    """sampled 只传有效前缀，含首拒绝替换词或全接受后的补充词。"""
    n = len(sampled)
    if not _integer(rejected) or not 1 <= n <= 6 or n + rejected != 6 or len(draft) != 5:
        raise ValueError("接受与拒绝计数不闭合")
    if (list(sampled[:-1]) != list(draft[:n-1]) or
            any(not _integer(t) or not 0 <= t < VOCAB for t in (*draft, *sampled, mask_id))):
        raise ValueError("接受前缀或词号异常")
    pos = np.asarray(target_positions)
    pages = np.asarray(blocks)
    if (pos.shape != (6,) or pos.dtype != np.int64 or
            np.any((pos < 0) | (pos >= 8192)) or not np.all(np.diff(pos) == 1)):
        raise ValueError("要求六个连续的 int64 位置")
    if (pages.shape != (64,) or pages.dtype != np.int32 or
            np.any(pages < 0) or not _integer(stride) or stride < 128):
        raise ValueError("需要 64 项 int32 页表和有效页步幅")

    def slots(p, keep):
        block = pages[np.minimum(p // 128, 63)].astype(np.int64)
        return np.where(keep & (block != 0), block * stride + p % 128, -1)

    base = int(pos[n-1]) + 1
    query = base + np.arange(5, dtype=np.int64)
    keep = np.arange(6) < n
    return DraftInput(
        np.array([sampled[-1]] + [mask_id] * 4, dtype=np.int32),
        np.where(keep, pos, 0), slots(pos, keep),
        np.minimum(query, 8191), slots(query, query < 8192),
        query + 1, min(base + 5, 8192), seed, temperature,
    )


def _sklansky32(rows):
    result = rows.copy()
    for h in (1, 2, 4, 8, 16):
        groups = result.reshape(-1, h * 2)
        groups[:, h:] += groups[:, h-1:h]
    return result


def guarded_prefix(mass, threshold, *, backend_scan=None):
    """返回细块前缀及路径。异常位型慢分支需要原后端，不用 NumPy 累加替代。"""
    if mass.shape != (1024,) or mass.dtype != np.float32:
        raise ValueError("需要一个 FP32 细块")
    threshold = np.float32(threshold)
    approx = mass.copy()
    for level in range(10):
        offset = 1 << level
        shifted = np.zeros_like(approx)
        shifted[offset:] = approx[:-offset]
        approx += shifted
    gap = np.min(np.abs(approx - threshold))
    if not gap <= abs(threshold) * np.float32(0.000075) + np.float32(2e-34):
        return approx, "fast"
    bits = mass.view(np.uint32)
    if np.any((bits != 0) & ((bits < 0x00800000) | (bits > 0x3f800000))):
        if backend_scan is None:
            raise ValueError("需要原后端的 cumsum")
        return backend_scan(mass), "backend"
    local = _sklansky32(mass.reshape(32, 32))
    totals = _sklansky32(local[:, -1])
    local[1:] = totals[:-1, None] + local[1:]
    return local.reshape(-1), "tree"


def rounded_add(base, bias):
    """有限 BF16 输入相加，FP32 中间结果按最近偶数舍入到 BF16。"""
    for x in (base, bias):
        if x.shape != (VOCAB,) or x.dtype != np.uint16:
            raise ValueError("词表行要求 129280 个 BF16 原始位")
        if np.any((x & 0x7f80) == 0x7f80):
            raise ValueError("合成算例仅支持有限输入")
    a, b = ((x.astype(np.uint32) << 16).view(np.float32) for x in (base, bias))
    raw = (a + b).view(np.uint32)
    return ((raw + 0x7fff + ((raw >> 16) & 1)) >> 16).astype(np.uint16)


def draft_chain(frame, base, weight, bias, sample, cache, out):
    """原词号作锚点，随后四步读取前一步词号的 Markov 嵌入。"""
    for x, shape, dtype in (
        (base, (5, VOCAB), np.uint16),
        (weight, (VOCAB, 256), np.uint16),
        (cache, (1, 5, VOCAB), np.uint16),
        (out, (1, 5), np.int64),
    ):
        if x.shape != shape or x.dtype != dtype or not x.flags.c_contiguous:
            raise ValueError("草稿张量的形状、类型或存储不匹配")
    if not _integer(frame.ids[0]) or not 0 <= frame.ids[0] < VOCAB:
        raise ValueError("锚点词号越界")
    embedding = weight[frame.ids[0]]
    for step in range(5):
        row = cache[0, step]
        row[:] = rounded_add(base[step], bias(step, embedding))
        token = sample(row, frame.temperature, frame.seed, int(frame.sample_positions[step]), step)
        if not _integer(token) or not 0 <= token < VOCAB:
            raise ValueError("采样词号越界")
        out[0, step] = token
        if step < 4:
            embedding = weight[token]


def verify_transition(graphs, captures, transition, prefixes):
    """复核五列采样直写和词内前缀的配对计数，返回有效回放数。"""
    if type(graphs) is not int or graphs < 0 or list(captures) != [1] * 5:
        raise ValueError("草稿图数或采样捕获次数异常")
    if len(transition) != 5 or len(prefixes) != 5:
        raise ValueError("需要五列检查记录")
    valid = set()
    for row, witness in zip(transition, prefixes):
        n, pad, col, token, cache, embedding = row
        first, second, mass, prefix, threshold, step, slow, reserved = witness
        if any(not _integer(value) for value in (*row, *witness)):
            raise ValueError("检查计数要求整数")
        if (not 0 <= n <= graphs or n + pad != graphs or
                any((col, token, cache, embedding))):
            raise ValueError("草稿词、列、全行缓存或 Markov 嵌入不匹配")
        if (first != graphs or second != graphs or not 0 <= slow <= graphs or
                any((mass, prefix, threshold, step, reserved))):
            raise ValueError("词内前缀检查不完整或存在逐位差异")
        valid.add(n)
    if len(valid) != 1:
        raise ValueError("五列有效回放数不一致")
    return valid.pop()


def unpack_gate(payload, rank):
    """逐字还原 T5 一层的 64 字门控载荷，返回五个词按原序排列的 Top3。"""
    if not _integer(rank) or not 0 <= rank < 8 or len(payload) != 64:
        raise ValueError("门控路号或字数异常")
    if any(not _integer(w) for w in payload):
        raise ValueError("门控字必须为整数")
    words = list(map(int, payload))
    ids = words[:15]
    if any(not 0 <= i < 128 for i in ids):
        raise ValueError("全局专家编号异常")
    expected = ids + [0] * 49
    for t in range(5):
        row = ids[t*3:t*3+3]
        if len(set(row)) != 3:
            raise ValueError("单词 Top3 重复")
        for j, expert in enumerate(row):
            peer = (expert // 16) ^ rank
            local = expert % 16
            expected[24 + t*3 + j] = peer*16 + local if peer < 4 else 255
            if peer < 4:
                expected[40 + t*4 + peer] |= 1 << local
        expected[16 + t] = expected[40 + t*4]
    if words != expected:
        raise ValueError("本路掩码、相对编号、四路掩码或填充字异常")
    return ids
