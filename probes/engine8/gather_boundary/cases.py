"""生成合成的 W2 输出、路由信息与跨层输入，独立计算逐位参考值。"""
import numpy as np


H = 5120
OUTPUTS = (9, 10, 11, 12, 13, 15, 16, 18, 20)


def bf16(x):
    """有限 FP32 数据按最近偶数舍入，BF16 位型存入 uint16。"""
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    return ((u + 0x7fff + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def fp32(x):
    return (x.astype(np.uint32) << 16).view(np.float32)


def rank_sum(parts):
    if parts.shape not in ((r, t, H) for r in (2, 8) for t in (5, 6)) or parts.dtype != np.uint16:
        raise ValueError("预期 2 或 8 份 BF16 T5/T6 输入")
    total = fp32(parts[0])
    for x in parts[1:]:
        total += fp32(x)
    return bf16(total)


def contributions(n, world, case, seed):
    parts = np.zeros((world, n, H), dtype=np.float32)
    if case == "random":
        parts[:] = np.random.default_rng(seed).standard_normal(parts.shape)
    elif case == "round":
        parts[0] = 1
        parts[1, :, ::2] = 1 / 256
        parts[1, :, 1::2] = 3 / 256
        if world == 8:
            # ((2**26 + 1) - 2**26) 在 FP32 中得到 0。更改累加顺序可能得到 1。
            parts[0, :, :512] = 2**26
            parts[1, :, :512] = 1
            parts[-1, :, :512] = -(2**26)
    elif case != "zero":
        raise ValueError(case)
    return bf16(parts)


def ffn(n, rank, layout, seed, alternate=False):
    """从双分量 FP16 的 W2 输出起算。返回算子实参及该 rank 的 BF16 输出。"""
    if n not in (5, 6) or not 0 <= rank < 8 or layout not in ("tp", "ep"):
        raise ValueError((n, rank, layout))
    k, experts = (6, 384) if n == 6 else (3, 128)
    rows, local = n*k, experts//8
    common = np.random.default_rng(seed)
    # 每个 token 的 Top-K 无重复，包含全部命中、部分命中、完全未命中的分片。
    ids = np.empty((n, k), dtype=np.int32)
    for t in range(n):
        owner = (seed + t) % 8
        ids[t] = common.choice(local, k, replace=False)
        ids[t] += local * (owner if t == 0 else (owner + np.arange(k)) % 8)
    scores = common.uniform(0.05, 0.8, ids.shape).astype(np.float32)
    ids = ids.ravel()
    g = np.random.default_rng(seed * 11 + rank)
    raw = g.standard_normal((rows, 2, H)).astype(np.float16)
    scale = g.uniform(0.01, 0.1, rows).astype(np.float32)
    shared = bf16(g.standard_normal((n, H)))
    if alternate:
        shared ^= np.uint16(0x8000)
    index = np.arange(rows, dtype=np.int32)
    if layout == "ep":
        experts = local
        ids -= local*rank
        live = np.flatnonzero((ids >= 0) & (ids < local))
        order = live[np.argsort(ids[live], kind="stable")]
        index.fill(-1)
        index[order] = np.arange(order.size, dtype=np.int32)
        tags = np.full(rows, -1, dtype=np.int32)
        hits = np.bincount(ids[live], minlength=local)
        tags[:order.size] = (ids[order] << 8) | hits[ids[order]]
        fields = [index, tags]
    else:
        fields = [ids]
    bias = g.standard_normal((experts, H), dtype=np.float32)
    routes = fp32(bf16(scores)).ravel()
    y = np.zeros((n, H), dtype=np.float32)
    for j, row in enumerate(index):
        if row < 0:
            continue
        v = raw[row, 0].astype(np.float32)*16 + raw[row, 1].astype(np.float32)
        v = (v + bias[ids[j]]) * scale[row]
        y[j//k] += fp32(bf16(v))*routes[j]
    result = bf16(fp32(bf16(y)) + fp32(shared))
    return [raw, bias, scale, *fields, scores, shared], result


def roll_inputs(n, seed, identity=False):
    g = np.random.default_rng(seed)
    residual = bf16(g.standard_normal((n, 4, H)))
    pre = g.uniform(0, 1, (n, 4)).astype(np.float32)
    post = g.uniform(0, 2, (n, 4)).astype(np.float32)
    comb = g.uniform(0, 0.5, (n, 4, 4)).astype(np.float32)
    if identity:
        residual.fill(0)
        post.fill(1)
        comb.fill(0)
    return {
        1: residual, 2: pre, 3: post, 4: comb,
        5: g.normal(0, 0.002, (24, 4*H)).astype(np.float32),
        6: g.uniform(0.75, 1.25, 3).astype(np.float32),
        7: g.normal(0, 0.25, 24).astype(np.float32),
        8: bf16(g.uniform(0.5, 1.5, H)),
        17: g.integers(-127, 128, (19, 160, 96, 32), dtype=np.int8),
        19: bf16(g.uniform(0.0001, 0.0005, 1792)),
    }


def roll_buffers(n, poison):
    arrays = {
        9: ((n, 4, H), np.uint16), 10: ((n, H), np.uint16),
        11: ((n, 4), np.float32), 12: ((n, 4, 4), np.float32), 13: ((n, 4), np.float32),
        14: ((n*(4*H + 20*32) + 20*256,), np.float32), 15: ((n, H), np.int8),
        16: ((n,), np.float32), 18: ((n, 1792), np.int32), 20: ((n, 1792), np.uint16),
    }
    return {i: np.full(shape, poison, dtype=dtype) for i, (shape, dtype) in arrays.items()}


def equal(label, expected, actual):
    if expected.shape != actual.shape or expected.dtype != actual.dtype:
        raise ValueError((label, expected.shape, actual.shape, expected.dtype, actual.dtype))
    if expected.tobytes() != actual.tobytes():
        mask = expected.view(np.uint8) != actual.view(np.uint8)
        raise ValueError(f"{label} 有 {int(mask.sum())} 字节不同，首个差异在字节 {int(mask.argmax())}")


def verify(inputs, reference, candidate):
    for key in OUTPUTS:
        a = reference[key]
        if not np.isfinite(fp32(a) if a.dtype == np.uint16 else a).all():
            raise ValueError(f"基准输出 {key} 存在非有限值")
        equal(f"输出 {key}", a, candidate[key])
    # 独立还原 W8A8 的 NZ 分块，核对每个整数点积以及反量化结果。
    weights = inputs[17].transpose(1, 3, 0, 2).reshape(H, -1)[:, :1792]
    raw = reference[15].astype(np.int32) @ weights.astype(np.int32)
    equal("Q_A/KV 整数点积", raw, reference[18])
    scale = fp32(inputs[19])[None, :] * reference[16][:, None]
    equal("Q_A/KV 反量化", bf16(raw.astype(np.float32)*scale), reference[20])
    return sum(reference[i].size for i in OUTPUTS)
