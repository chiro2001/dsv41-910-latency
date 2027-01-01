"""复算三种库在同批九个位置轮换后的种子配对差值和同库波动。"""
import csv
from pathlib import Path
from statistics import mean, median
import sys

from breadth import FIELDS
from compare import CASES
from crossover import BUILDS, SEEDS, validate_frame
from verify import require, table

SCREEN, REPLAY = 2091, 2113
BASE, B, C = 1965, 2088, 2090
SLOTS = (BASE, B, C, *range(2107, 2113))
SOURCES = (BASE, B, C, B, C, BASE, C, BASE, B)
ORDERS = {SCREEN: [*BUILDS[:12], 2075, 2076, *range(2085, 2091)],
          REPLAY: [*BUILDS[:11], *SLOTS]}


def aliases(slots, sources, builds=(BASE, B, C)):
    require(len(sources) == len(slots) == len(set(slots)) == 9, "位置有重复或缺失")
    require(len(set(builds)) == len(builds) == 3, "需要三种不同实现")
    for i in range(3):
        for group in sources[3*i:3*i+3], sources[i::3]:
            require(set(group) == set(builds), "行列不平衡")
    return {b: tuple(slot for slot, source in zip(slots, sources, strict=True) if source == b)
            for b in builds}


def load(folder, orders=ORDERS):
    frames = {}
    for start, order in orders.items():
        for offset, seed in enumerate(SEEDS):
            run = start + offset
            rows = table(folder, f"quick-{run}.csv", FIELDS, ("steady", "mixed"))
            for key, values in validate_frame(rows, run, seed, order).items():
                frames[start, seed, *key] = values
    return frames


def report(frames, orders=ORDERS, slots=SLOTS, sources=SOURCES):
    screen, replay_start = orders
    base_id, *others = slots[:3]
    require(screen < replay_start and tuple(orders[replay_start][-9:]) == slots, "轮换位置不符")
    groups = aliases(slots, sources, slots[:3])
    for b in others:
        for mode, length in CASES:
            for i, metric in enumerate(("mean", "p95")):
                first, gains, spans = [], [], []
                for seed in SEEDS:
                    initial = frames[screen, seed, mode, length]
                    replay = frames[replay_start, seed, mode, length]
                    first.append(initial[base_id][i] - initial[b][i])
                    base, target = ([replay[k][i] for k in groups[source]] for source in (base_id, b))
                    gains.append(mean(base) - mean(target))
                    spans.extend(max(samples) - min(samples) for samples in (base, target))
                yield (b, mode, length, metric, round(mean(first), 6), round(mean(gains), 6),
                       sum(x > 0 for x in gains), round(min(gains), 6),
                       *(round(f(spans), 6) for f in (min, median, max)))


COLUMNS = ("build predecessor length metric screen_us balanced_us seed_wins worst_seed_us "
           "min_span_us median_span_us max_span_us").split()


if __name__ == "__main__":
    rows = list(report(load(Path(__file__).resolve().parent)))
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(COLUMNS)
    writer.writerows(rows)
