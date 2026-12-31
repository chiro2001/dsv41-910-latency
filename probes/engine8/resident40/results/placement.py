"""在完整交叉组内分开测量代码位置、三槽读取及两者交互。正数为节省的微秒。"""
import argparse
import json
from collections import defaultdict
from math import isfinite
from pathlib import Path
from statistics import mean

from compare import CASES, select
from verify import require

# 位移均相对现有向量入口。每组先列原算法，再列三槽算法。
PAIRS = {0: (1686, 1810), 448: (1800, 1802), 2048: (1813, 1814), 4096: (1817, 1818)}


def effects(a, b, c, d):
    """a、b 是原位置的原算法和三槽，c、d 是移动后的两个版本。"""
    require(all(isfinite(x) and x > 0 for x in (a, b, c, d)), "无效用时")
    return dict(placement=a-c, prefetch=c-d, total=a-d, interaction=(c-d)-(a-b))


def summarize(frames, pairs=PAIRS):
    require(0 in pairs and len(pairs) > 1 and len({i for row in pairs.values() for i in row})
            == 2*len(pairs), "每个位置需要不同的对照和实验构建")
    require(frames, "未提供完整批次")
    seen = defaultdict(set)
    grouped = defaultdict(list)
    a, b = pairs[0]
    for (run, seed, mode, length), times in frames.items():
        case = mode, length
        require(case in CASES, case)
        seen[run, seed].add(case)
        for offset, (c, d) in pairs.items():
            require({a, b, c, d} <= times.keys(), ("交叉组缺失", run, seed, offset))
            for i in (0, 1):
                values = effects(*(times[k][i] for k in (a, b, c, d)))
                for field, saving in values.items():
                    grouped[offset, field, i, case, seed].append(saving)
    require(all(cases == set(CASES) for cases in seen.values()), "缺少执行条件")
    seeds = sorted({seed for _, seed in seen})

    def summarize_pair(offset, field):
        def cell(stat, case):
            return mean(mean(grouped[offset, field, stat, case, s]) for s in seeds)
        def floor(stat):
            return min(min(grouped[offset, field, stat, case, s]) for s in seeds for case in CASES)
        return dict(average=[cell(0, c) for c in CASES], p95=[cell(1, c) for c in CASES],
                    worst=[floor(0), floor(1)])

    return dict(seeds=seeds, positions={
        off: {name: summarize_pair(off, name) for name in ("placement", "prefetch", "total", "interaction")}
        for off in pairs})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=int, nargs="+")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    result = summarize(select(Path(__file__).resolve().parent, args.runs))
    if args.json:
        print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))
        return
    print("种子", *result["seeds"])
    print("相对位移 构建 变化  连续短/长、混排短/长的均值收益  最差帧均值/P95 收益 (µs)")
    labels = dict(placement="仅移位", prefetch="同址预取", total="合计", interaction="预取收益变化")
    for off, row in result["positions"].items():
        for field, cells in row.items():
            print(off, "/".join(map(str, PAIRS[off])), labels[field],
                  *(f"{x:+.2f}" for x in cells["average"] + cells["worst"]))


if __name__ == "__main__":
    main()
