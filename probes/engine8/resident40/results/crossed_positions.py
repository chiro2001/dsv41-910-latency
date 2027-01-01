"""按种子汇总三轮九位置试验。每轮在相同上下文中先减去同轮对照。"""
import csv
from pathlib import Path
from statistics import mean
import sys

from positions import B, BASE, C, ORDER, ROUNDS, SEEDS, SLOTS, SOURCES, TEST, cases, load
from verify import require


def placement(orders):
    names = dict(zip(SLOTS, SOURCES, strict=True))
    rotated = {}
    for run in ROUNDS:
        group = orders[run][-9:]
        require(len(orders[run]) == 20 and set(group) == set(SLOTS), "位置数")
        v = tuple(names[b] for b in group)
        for i in range(3):
            for row in v[3*i:3*i+3], v[i::3]:
                require(set(row) == {BASE, B, C}, "同轮行列不平衡")
        rotated[run] = group
    for labels in zip(*rotated.values(), strict=True):
        require({names[t] for t in labels} == {BASE, B, C}, "绝对位置未轮全")
    return rotated, names


def report(rounds):
    slots, names = placement(ORDER)
    require(set(rounds) == set(ROUNDS), "轮次")
    for b in (B, C):
        for mode, length in cases(TEST):
            for i, metric in enumerate(("mean", "p95")):
                pairs = []
                for seed in SEEDS:
                    gains = []
                    for run in ROUNDS:
                        v = rounds[run][seed, mode, length]
                        def average(build):
                            return mean(v[k][i] for k in slots[run] if names[k] == build)
                        gains.append(average(BASE) - average(b))
                    pairs.append(tuple(gains))
                by_seed = list(map(mean, pairs))
                by_round = list(map(mean, zip(*pairs, strict=True)))
                yield (b, mode, length, metric, *(round(x, 6) for x in by_round),
                       round(mean(by_seed), 6), sum(x > 0 for x in by_seed),
                       sum(min(v) > 0 for v in pairs), round(min(by_seed), 6),
                       round(max(by_round) - min(by_round), 6))


COLUMNS = ("build predecessor length metric first_us second_us third_us balanced_us "
           "seed_wins wins_every_round worst_seed_us round_span_us")


if __name__ == "__main__":
    folder = Path(__file__).resolve().parent
    rows = list(report({n: load(folder, n) for n in ROUNDS}))
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(COLUMNS.split())
    writer.writerows(rows)
