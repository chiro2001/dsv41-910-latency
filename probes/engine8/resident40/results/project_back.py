"""冻结四组回放，分别从已验收基准与相近改动外推整步。"""
from collections import Counter
from pathlib import Path
from statistics import mean

from compare import CASES, compare, select
from project_prefix import measured
from verify import require

STARTS = (1967, 1980, 1990, 2000)
RUNS = tuple(n for start in STARTS for n in range(start, start + 4))
SEEDS = (79, 77, 78, 80)
TARGET = 1965


def forecast(frames, anchor, measured_ms):
    require(len(frames) == 64 and {k[0] for k in frames} == set(RUNS), "批次不符")
    require(len(measured_ms) == 2 and min(measured_ms) > 0, "基准不完整")
    coverage = Counter()
    for (run, seed, mode, length), group in frames.items():
        require(SEEDS[RUNS.index(run) % 4] == seed, "种子次序")
        require({1862, 1962, TARGET} <= group.keys(), "对照覆盖不足")
        coverage[seed, mode, length] += 1
    require(coverage == {(s, m, l): 4 for s in SEEDS for m, l in CASES}, "同帧次数")
    _, gain, worst = compare(frames, anchor, TARGET)
    raw = [mean(gain[i:i + 4:2]) for i in (0, 1)]
    by_group = [compare({k: v for k, v in frames.items() if start <= k[0] < start + 4},
                        anchor, TARGET)[1] for start in STARTS]
    require(all(abs(mean(row[i] for row in by_group) - x) < 1e-6 for i, x in enumerate(gain)),
            "按组与按种子复算不符")
    return dict(gain_us=raw, worst_us=worst,
                mean_wins=sum(g[anchor][0] > g[TARGET][0] for g in frames.values()),
                p95_wins=sum(g[anchor][1] > g[TARGET][1] for g in frames.values()),
                estimate_ms=[t - v / 1000 for t, v in zip(measured_ms, raw)])


def project(folder):
    frames = select(folder, RUNS)
    return {anchor: forecast(frames, anchor, measured(folder, last, anchor))
            for anchor, last in ((1862, 1880), (1962, 1973))}


if __name__ == "__main__":
    for anchor, result in project(Path(__file__).resolve().parent).items():
        print(anchor, result)
