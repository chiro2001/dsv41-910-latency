"""按帧分解完整析因试验，报告单项、交互项及其对应的留一种子范围。"""
import argparse
from collections import defaultdict
from math import isclose
from pathlib import Path
from statistics import mean

from compare import CASES, select
from verify import require


def coefficients(times):
    """按二进制组合编号。空集为基准，其余项为相对基准的节省时间。"""
    n = len(times)
    require(n >= 2 and n & (n - 1) == 0, "需要完整的二水平组合")
    gains = [times[0] - x for x in times]
    out = gains.copy()
    bit = 1
    while bit < n:
        for m in range(n):
            if m & bit:
                out[m] -= out[m ^ bit]
        bit *= 2
    for m in range(n):
        total = sum(v for k, v in enumerate(out) if k & m == k)
        require(isclose(total, gains[m], abs_tol=1e-7), ("重建误差", m))
    return out


def analyze(frames, builds):
    """同种子先平均重复批次。支持多个因素，按低位到高位指定开关。"""
    require(len(builds) >= 2 and len(set(builds)) == len(builds), "构建缺失或重复")
    seeds = sorted({s for _, s, _, _ in frames})
    require(len(seeds) >= 2, "留一至少需要两个种子")
    groups = defaultdict(list)
    for (run, seed, mode, length), values in frames.items():
        require(set(builds) <= values.keys(), ("缺少同帧构建", run, seed, mode, length))
        require((mode, length) in CASES, (mode, length))
        for field in (0, 1):
            terms = coefficients([values[b][field] for b in builds])
            for mask, term in enumerate(terms[1:], 1):
                groups[mode, length, field, mask, seed].append(term)
    for mode, length in CASES:
        for field in (0, 1):
            for mask in range(1, len(builds)):
                samples = [groups[mode, length, field, mask, s] for s in seeds]
                require(all(samples), ("缺少种子", mode, length))
                x = [mean(g) for g in samples]
                loo = [mean(x[:i] + x[i+1:]) for i in range(len(x))]
                yield mode, length, field, mask, len(x), mean(x), min(loo), max(loo)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=int)
    parser.add_argument("--builds", nargs="+", type=int, required=True)
    args = parser.parse_args()
    frames = select(Path(__file__).resolve().parent, args.runs)
    print("前驱 长度 统计量 组合位掩码 种子数 贡献 留一最小 留一最大，单位 µs")
    for mode, length, field, mask, count, *stats in analyze(frames, args.builds):
        print(mode, length, ("mean", "p95")[field], mask, count, *(f"{x:+.3f}" for x in stats))
