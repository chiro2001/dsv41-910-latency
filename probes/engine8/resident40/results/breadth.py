"""按同一批、种子、长度和前驱，逐条对照完整二元组合中的每条边。"""
import argparse
import csv
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from statistics import mean
import sys

from compare import CASES
from verify import require, table

FIELDS = "run build length seed predecessor samples mean_us p95_us saved_vs_1030_us"


@dataclass(frozen=True)
class Sweep:
    operators: tuple
    builds: tuple   # Index is the set of enabled operators encoded as a bit mask.
    runs: tuple     # Each entry is (run, seed).
    parent: int     # Unmodified build, separate from the empty set.
    baseline: int

    def __post_init__(self):
        require(self.operators and len(set(self.operators)) == len(self.operators), "方向重复或为空")
        require(len(set(self.builds)) == len(self.builds) == 1 << len(self.operators), "组合不完整")
        require(not {self.parent, self.baseline}.intersection(self.builds), "原库与组合重名")
        require(len(self.runs) == len(dict(self.runs)) and self.runs, "批号重复或为空")

    def label(self, mask):
        return "+".join(k for i, k in enumerate(self.operators) if mask & (1 << i)) or "off"

    def edges(self):
        for i, op in enumerate(self.operators):
            for mask, before in enumerate(self.builds):
                if not mask & (1 << i):
                    yield op, self.label(mask), before, self.builds[mask | (1 << i)]
        for name, base in (("parent", self.parent), ("baseline", self.baseline)):
            for mask, after in enumerate(self.builds):
                yield name, self.label(mask), base, after


FIRST = Sweep(("ready", "release", "history"), tuple(range(2007, 2015)),
              tuple(zip(range(2015, 2019), (79, 77, 78, 80))), 1965, 1862)
SECOND = Sweep(("post_load", "residual", "leaf"), tuple(range(2019, 2027)),
               tuple(zip(range(2027, 2031), (79, 77, 78, 80))), 1965, 1862)
# The empty set already performs early conversion before waiting for WoB.
# The two external controls correspond to the two history schedules.
GATE = Sweep(("products", "after_release", "history120"), tuple(range(2125, 2133)),
             tuple(zip(range(2133, 2137), (79, 77, 78, 80))), 1965, 2090)
# With all options off the vector score normalization is issued before scalar masks.
TOP6 = Sweep(("quotient", "index_first", "history120"), tuple(range(2145, 2153)),
             tuple(zip(range(2153, 2157), (79, 77, 78, 80))), 1965, 2090)
SWEEPS = {s.runs[-1][0]: s for s in (FIRST, SECOND, GATE, TOP6)}


def load(folder, sweep):
    frames = {}
    for run, seed in sweep.runs:
        path = f"quick-{run}.csv"
        rows = table(folder, path, FIELDS, ("mixed", "steady"))
        for row in rows:
            key = (run, seed, row["predecessor"], row["length"])
            require((row["run"], row["seed"]) == (run, seed) and key[2:] in CASES, key)
            build = row["build"]
            frame = frames.setdefault(key, {})
            require(build not in frame, (key, build))
            frame[build] = row["mean_us"], row["p95_us"], row["samples"]
    return frames


def report(frames, sweep=FIRST):
    expected = {(run, seed, m, l) for run, seed in sweep.runs for m, l in CASES}
    require(frames.keys() == expected, "缺少配对条件")
    builds = {*sweep.builds, sweep.parent, sweep.baseline}
    for k, f in frames.items():
        require(builds <= f.keys(), ("缺少对照", k))
        require(len({f[b][2] for b in builds}) == 1, ("采样数不同", k))
        require(all(isfinite(x) and x > 0 for b in builds for x in f[b]), ("非法计时", k))
    seeds = sorted({s for _, s in sweep.runs})
    for op, context, before, after in sweep.edges():
        for mode, length in CASES:
            # Average repeats of the same seed before averaging across seeds.
            # P95 here is a difference of reported quantiles, never a pooled P95.
            paired = []
            for seed in seeds:
                group = [frames[r, s, mode, length] for r, s in sweep.runs if s == seed]
                paired.append(tuple(mean(f[before][i] - f[after][i] for f in group) for i in (0, 1)))
            mu, tail = zip(*paired)
            yield (op, context, before, after, mode, length, len(seeds),
                   sum(v > 0 for v in mu), sum(v > 0 for v in tail),
                   *(round(v, 6) for v in (mean(mu), mean(tail), min(mu), min(tail))))


HEADER = ("contrast context before after predecessor length seeds mean_wins p95_wins "
          "mean_saved_us p95_saved_us worst_mean_us worst_p95_us").split()


def main():
    directory = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("last", type=int, choices=SWEEPS, help="该组末批编号")
    plan = SWEEPS[parser.parse_args().last]
    rows = list(report(load(directory, plan), plan))
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(HEADER)
    writer.writerows(rows)


if __name__ == "__main__":
    main()
