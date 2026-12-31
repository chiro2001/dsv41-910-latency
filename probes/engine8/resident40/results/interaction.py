"""对同帧的两项变换计算联合收益，并复核单项相加的预测误差。"""
import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean

from compare import CASES, select
from verify import require


def interaction(frames, base, left, right, both):
    builds = (base, left, right, both)
    require(len(set(builds)) == 4, "需要四个不同构建")
    by_seed = defaultdict(list)
    for (run, seed, mode, length), row in frames.items():
        require(set(builds) <= row.keys(), ("缺少同帧对照", run, seed, builds))
        c, a, b, x = (row[k][0] for k in builds)
        # 预测误差为正时，组合比两个单项收益之和更快。
        by_seed[mode, length, seed].append((c-a, c-b, c-x, a+b-c-x, row[base][1]-row[both][1]))
    seeds = sorted({k[2] for k in by_seed})
    require(seeds and len(by_seed) == len(CASES)*len(seeds), "条件覆盖不完整")
    for mode, length in CASES:
        per_seed = [by_seed[mode, length, s] for s in seeds]
        require(all(per_seed), (mode, length))
        values = tuple(mean(mean(v[k] for v in group) for group in per_seed) for k in range(5))
        yield (mode, length, len(seeds), *values)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", nargs="+", type=int)
    p.add_argument("--builds", nargs=4, required=True, type=int, metavar=("对照", "单项甲", "单项乙", "组合"))
    args = p.parse_args()
    frames = select(Path(__file__).resolve().parent, args.runs)
    print("前驱 长度 种子数 单项甲 单项乙 组合 组合减两项之和 组合P95，收益单位 µs")
    for mode, length, n, *stats in interaction(frames, *args.builds):
        print(mode, length, n, *(f"{x:+.2f}" for x in stats))
