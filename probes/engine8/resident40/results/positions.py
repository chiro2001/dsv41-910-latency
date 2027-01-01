"""校验独立 T6 页内位置实验。额外总长度不进入固定长度榜单。"""
import csv
from math import isfinite
from pathlib import Path
from statistics import mean, median
import sys

from breadth import FIELDS
from crossover import BUILDS, SEEDS, validate_frame
from latin import BASE, B, C, SLOTS, SOURCES, aliases
from verify import require, table

CAL, TEST = 2117, 2121
NEW = (192, 2112, 319, 2239)
ROUNDS = (TEST, 2137, 2141)
LENGTHS = {CAL: (128, 2048, *NEW), **{r: NEW for r in ROUNDS}}
ORDER = {CAL: BUILDS[:12]}
for shift, run in enumerate(ROUNDS):
    positions = [SLOTS[3*i + (j+shift) % 3] for i in range(3) for j in range(3)]
    ORDER[run] = (*BUILDS[:11], *positions)
MODES = ("steady", "mixed")
TIMES = "batch_s cumulative_s verify_s measure_s remainder_s wall_s frames first_s active_s"
HEADER = "run position builds seeds verify calls " + TIMES


def cases(start):
    return [(mode, length) for mode in MODES for length in LENGTHS[start]]


def validate_cost(rows, start):
    require(len(rows) == 4, "四颗种子")
    n, m = len(ORDER[start]), len(LENGTHS[start])
    elapsed = 0.0
    period = None
    for i, r in enumerate(rows):
        require((int(r["run"]), int(r["position"]), int(r["builds"]), int(r["seeds"]), int(r["frames"]))
                == (start + i, i + 1, n, 1, m), r)
        require(int(r["calls"]) == m * (1 + 2 * n + n * (2 * n + 1)), "轮次")
        require(r["verify"] == ("shadow" if start == CAL else "fast"), "校验模式")
        t = {field: float(r[field]) for field in TIMES.split()}
        require(all(isfinite(x) and x > 0 for x in t.values()), t)
        require(abs(t["batch_s"] - sum(t[k] for k in ("verify_s", "measure_s", "remainder_s"))) < 3e-6, t)
        require(elapsed + t["batch_s"] <= t["cumulative_s"] + 2e-6 < t["wall_s"] <= t["active_s"], t)
        elapsed = t["cumulative_s"]
        times = t["wall_s"], t["first_s"], t["active_s"]
        require(times[1] < times[2] and (period is None or period == times), times)
        period = times


def load(folder, start):
    require(start in LENGTHS, "批号")
    with (folder / f'position-cost-{start+3}.csv').open() as f:
        reader = csv.DictReader(f)
        require(reader.fieldnames == HEADER.split(), "计时字段")
        validate_cost(list(reader), start)
    rows = table(folder, f'position-cases-{start+3}.csv', FIELDS, MODES)
    require({r["run"] for r in rows} == set(range(start, start + 4)), "批次")
    frames = {}
    for i, seed in enumerate(SEEDS):
        run = start + i
        batch = [r for r in rows if r["run"] == run]
        value = validate_frame(batch, run, seed, ORDER[start], cases(start))
        for r in batch:
            k = r["predecessor"], r["length"]
            require(abs(value[k][1030][0] - r["mean_us"] - r["saved_vs_1030_us"]) <= 2e-6, r)
        for key, v in value.items():
            frames[seed, *key] = v
    return frames


def report(frames):
    groups = aliases(SLOTS, SOURCES)
    for b in (B, C):
        for mode, length in cases(TEST):
            for i, metric in enumerate(("mean", "p95")):
                gains, spans = [], []
                for seed in SEEDS:
                    v = frames[seed, mode, length]
                    base, other = ([v[k][i] for k in groups[j]] for j in (BASE, b))
                    gains.append(mean(base) - mean(other))
                    spans.extend(max(x) - min(x) for x in (base, other))
                yield (b, mode, length, metric, round(mean(gains), 6), sum(x > 0 for x in gains),
                       round(min(gains), 6), round(median(spans), 6), round(max(spans), 6))


COLUMNS = "build predecessor length metric balanced_us seed_wins worst_seed_us median_span_us max_span_us"


if __name__ == "__main__":
    folder = Path(__file__).resolve().parent
    load(folder, CAL)
    rows = list(report(load(folder, TEST)))
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(COLUMNS.split())
    writer.writerows(rows)
