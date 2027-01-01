"""对照原始调度、只更改分派顺序、跨波提前读入三组的分步收益。"""
import json
from math import isfinite
from pathlib import Path
from statistics import mean

from compare import CASES, compare, select
from verify import require, table

FIELDS = "run length seed half layers active full tail0 tail1 tail2 tail3 adjacent"
RUNS = (1922, 1923, 1924, 1925)
SEEDS = (79, 77, 78, 80)


def wave_counts(rows):
    result = {}
    for r in rows:
        require(all(isfinite(v) and v >= 0 and int(v) == v for v in r.values()), "计数")
        key = r["length"], r["seed"], r["half"]
        require(r["run"] == 1893 and r["layers"] == 40 and key not in result, "重复或错误来源")
        tails = [r[f"tail{i}"] for i in range(4)]
        require(sum(tails) == 40 and r["active"] == r["full"]*4 +
                sum(i*n for i, n in enumerate(tails)), "尾波数量不闭合")
        require(r["full"] <= 8*40+tails[0] and r["adjacent"] == r["full"]-40, "完整波数量")
        result[key] = int(r["adjacent"])
    require(set(result) == {(l, s, h) for l in (128, 2048) for s in (77, 79) for h in (0, 1)},
            "输入缺失")
    return {l: mean(x for k, x in result.items() if k[0] == l) for l in (128, 2048)}


def scenario(adjacent, hidden=.30, start=.50):
    require(all(isfinite(v) and v >= 0 for v in (adjacent, hidden, start)), "参数")
    return dict(transitions=adjacent, moved_bytes=adjacent*24*122880,
                scenario_us=round(adjacent*hidden-40*start, 4),
                break_even_us=round(40*start/adjacent, 4) if adjacent else None)


def split(frames):
    expect = {(r, s, m, l) for r, s in zip(RUNS, SEEDS) for m, l in CASES}
    require(set(frames) == expect, "种子与执行顺序不完整")
    members = {600, 813, 1030, 1503, 1612, 1642, 1686, 1688, 1767, 1810,
               1862, 1905, *range(1916, 1922)}
    require(all(set(data) == members for data in frames.values()), "候选对照变化")
    def gain(a, b):
        return compare(frames, a, b)[1][:4]
    def delta(x, y):
        return [a-b for a, b in zip(x, y, strict=True)]
    cost = gain(1862, 1916)
    outputs = {"dispatch": cost}
    for n in range(1917, 1922):
        gross = gain(1916, n)
        net = gain(1862, n)
        require(all(abs(a-b-c) < .000001 for a, b, c in zip(net, gross, cost)), "分项不闭合")
        outputs["vs_dispatch_"+str(n)] = gross
        outputs["vs_base_"+str(n)] = net
    outputs["shift_only"] = gain(1862, 1905)
    outputs["first_read"] = gain(1917, 1919)
    outputs["first_read_with_shift"] = gain(1921, 1920)
    outputs["shift_x_first_read"] = delta(outputs["first_read_with_shift"], outputs["first_read"])
    return {k: [round(y, 3) for y in v] for k, v in outputs.items()}


def report(folder):
    rows = table(folder, "wave-counts-1893.csv", FIELDS)
    return dict(inputs={k: scenario(n) for k, n in wave_counts(rows).items()},
                cases=CASES, gain_us=split(select(folder, RUNS)))


if __name__ == "__main__":
    print(json.dumps(report(Path(__file__).resolve().parent), indent=2, allow_nan=False))
