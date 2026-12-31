"""从逐帧汇总复算同批相对收益。同种子先平均，重复测量不增加种子权重。"""
import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean

from verify import check_quick, require, table

CASES = [(mode, length) for mode in ("steady", "mixed") for length in (128, 2048)]


def select(folder, runs):
    check_quick(folder)
    frames = defaultdict(dict)
    for file in sorted(folder.glob("quick-*.csv")):
        for row in table(folder, file.name,
                         "run build length seed predecessor samples mean_us p95_us saved_vs_1030_us",
                         ("steady", "mixed")):
            if row["run"] in runs:
                key = row["run"], row["seed"], row["predecessor"], row["length"]
                frames[key][row["build"]] = row["mean_us"], row["p95_us"]
    require({k[0] for k in frames} == set(runs), "有批次缺少快测数据")
    return frames


def compare(frames, base, candidate):
    groups = defaultdict(list)
    for (run, seed, mode, length), values in frames.items():
        if candidate not in values:
            continue
        require(base in values, ("该批缺少指定对照", run, base))
        pair = tuple(a-b for a, b in zip(values[base], values[candidate]))
        groups[mode, length, seed].append(pair)
    seeds = sorted({k[-1] for k in groups})
    require(seeds, ("未找到候选", candidate))
    require(len(groups) == len(CASES)*len(seeds), ("缺少帧", candidate))
    def gain(mode, length, i):
        return mean(mean(x[i] for x in groups[mode, length, s]) for s in seeds)
    gains = [gain(m, l, i) for i in (0, 1) for m, l in CASES]
    worst = [min(x[i] for xs in groups.values() for x in xs) for i in (0, 1)]
    return seeds, gains, worst


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=int, nargs="+", help="批次编号")
    parser.add_argument("--base", type=int, default=1030, help="同帧对照构建")
    parser.add_argument("--builds", type=int, nargs="+", required=True, help="候选构建")
    args = parser.parse_args()
    frames = select(Path(__file__).resolve().parent, args.runs)
    print("构建 种子 均值节省(连续短、长、混排短、长) P95节省(同序) 最差帧均值和P95节省，单位µs")
    for candidate in args.builds:
        seeds, gains, worst = compare(frames, args.base, candidate)
        print(candidate, ",".join(map(str, seeds)), *(f"{x:+.2f}" for x in gains+worst))


if __name__ == "__main__":
    main()
