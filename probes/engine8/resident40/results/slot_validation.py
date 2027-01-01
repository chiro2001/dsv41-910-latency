"""留一颗种子，检验固定加载位置偏差能否解释另一颗种子的轮间差异。"""
import csv
from pathlib import Path
from statistics import mean
import sys

from crossed_positions import B, BASE, C, ORDER, ROUNDS, SEEDS, TEST, cases, load, placement


def scores(frames):
    slots, names = placement(ORDER)
    for mode, length in cases(TEST):
        for i, metric in enumerate(("mean", "p95")):
            def vector(run, seed):
                v = frames[run][seed, mode, length]
                return [v[k][i] for k in slots[run]]

            def difference(x, run, build):
                def cost(source):
                    return mean(t for k, t in zip(slots[run], x, strict=True) if names[k] == source)
                return cost(BASE) - cost(build)

            for b in (B, C):
                errors = []
                for held in SEEDS:
                    # 每颗训练种子按三轮平均，每个绝对位置恰好见过三个实现各一次。
                    fit = [vector(r, seed) for r in ROUNDS for seed in SEEDS if seed != held]
                    slot_cost = [mean(col) for col in zip(*fit, strict=True)]
                    raw = [difference(vector(r, held), r, b) for r in ROUNDS]
                    reference = mean(raw)
                    for r, gain in zip(ROUNDS, raw, strict=True):
                        correction = difference(slot_cost, r, b)
                        errors.append((abs(gain - reference), abs(gain - correction - reference)))
                before, after = zip(*errors)
                yield (b, mode, length, metric, len(errors), sum(a > c for a, c in errors),
                       *(round(x, 6) for x in (mean(before), mean(after), max(before), max(after))))


COLUMNS = "build predecessor length metric pairs improved raw_mae_us corrected_mae_us raw_max_us corrected_max_us"


if __name__ == "__main__":
    folder = Path(__file__).resolve().parent
    rows = list(scores({r: load(folder, r) for r in ROUNDS}))
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(COLUMNS.split())
    writer.writerows(rows)
