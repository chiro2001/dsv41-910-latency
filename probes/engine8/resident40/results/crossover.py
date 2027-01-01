"""复算原序、换位和复原的同帧对照。保留两次原序之间的变化。"""
import csv
import sys
from math import isfinite
from pathlib import Path
from statistics import mean

from breadth import FIELDS
from compare import CASES
from verify import require, table

STARTS = (2095, 2099, 2103)
SEEDS = (79, 77, 78, 80)
BUILDS = (600, 813, 1030, 1503, 1612, 1642, 1686, 1688, 1767, 1862, 1962, 1965, *range(2043, 2051))
PAIRS = ((1862, 2043), (1962, 2045), (1965, 2048), (2047, 2050))


def order(start):
    require(start in STARTS, "批号")
    sequence = list(BUILDS)
    if start == STARTS[1]:
        for base, candidate in PAIRS:
            i, j = sequence.index(base), sequence.index(candidate)
            sequence[i], sequence[j] = sequence[j], sequence[i]
    return sequence


def validate(rows, start, offset):
    return validate_frame(rows, start + offset, SEEDS[offset], order(start))


def validate_frame(rows, run, seed, sequence, cases=CASES):
    frames = {key: {} for key in cases}
    for r in rows:
        k = r["predecessor"], r["length"]
        b = r["build"]
        require(k in frames and b not in frames[k], (run, k, b))
        require((r["run"], r["seed"], r["samples"]) == (run, seed, len(sequence)), "题型或重复次数不符")
        v = r["mean_us"], r["p95_us"]
        require(all(isfinite(x) and x > 0 for x in v), "非法时间")
        frames[k][b] = v
    require(all(tuple(group) == tuple(sequence) for group in frames.values()), ("加载次序不符", run))
    return frames


def load(folder):
    frames = {}
    for start in STARTS:
        for i, seed in enumerate(SEEDS):
            rows = table(folder, f"quick-{start+i}.csv", FIELDS, ("steady", "mixed"))
            for key, values in validate(rows, start, i).items():
                frames[start, seed, *key] = values
    return frames


def split(a, b, c):
    # Average the two original-order observations before assigning equal weight to both orders.
    original = (a + c) / 2
    return (original + b) / 2, (original - b) / 2, c - a


def report(frames):
    for x, y in PAIRS:
        for mode, length in CASES:
            for i, metric in enumerate(("mean", "p95")):
                rows = []
                for seed in SEEDS:
                    groups = [frames[n, seed, mode, length] for n in STARTS]
                    gains = [v[x][i] - v[y][i] for v in groups]
                    rows.append((*gains, *split(*gains)))
                yield (x, y, mode, length, metric,
                       *(round(mean(col), 6) for col in zip(*rows, strict=True)),
                       sum(min(row[:3]) > 0 for row in rows),
                       round(max(abs(row[4]) for row in rows), 6))


COLUMNS = ("before after predecessor length metric original_us swapped_us restored_us "
           "balanced_us order_component_us repeat_delta_us wins_all_three max_abs_order_us").split()


if __name__ == "__main__":
    rows = list(report(load(Path(__file__).resolve().parent)))
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(COLUMNS)
    writer.writerows(rows)
