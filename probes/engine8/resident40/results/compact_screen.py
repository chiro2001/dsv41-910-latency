"""比较同一组 W1 候选在 18 库和 26 库快测的用时、次序和方向。"""
from pathlib import Path
import csv
import sys

from breadth import FIELDS
from crossover import SEEDS, validate_frame
from first_rank import estimate, model, verify_rows
from flat_pairs import indexed, paired
from queue_cost import counts, predict
from verify import require, table

ARMS = tuple(range(2514, 2526))
CONTROL = (600, 813, 1030, 1503, 1642, 2397)
HEADER = "build rank26 rank18 mean26_us mean18_us p95_26_us p95_18_us sign_agree16 wins26 wins18"


def forecast(folder):
    m = model(folder, verify_rows(folder))
    width = len(ARMS)+len(CONTROL)
    first = estimate(m, width)
    return first["start_first_s"], predict(m["cost"], [width]*4)["queue_wall_s"]


def assess(full, compact):
    require(set(full) == set(compact) and len(full) == 16, "短长、种子或前序缺失")
    cols = set(ARMS+CONTROL)
    require(all(set(full[k]) >= cols == set(compact[k]) for k in full), "名单")
    groups = [[r[k] for k in full] for r in (full, compact)]
    scores = [{b: paired(z, 2397, b) for b in ARMS} for z in groups]
    orders = [sorted(ARMS, key=lambda b: (-d[b][0], b)) for d in scores]
    for b in ARMS:
        a, c = (s[b] for s in scores)
        agree = sum((full[k][2397][0] > full[k][b][0]) ==
                    (compact[k][2397][0] > compact[k][b][0]) for k in full)
        yield b, *(o.index(b)+1 for o in orders), a[0], c[0], a[1], c[1], agree, a[2], c[2]


def review(folder):
    z = {}
    for run, seed in enumerate(SEEDS, 2713):
        rows = table(folder, f"quick-{run}.csv", FIELDS, ("steady", "mixed"))
        for (mode, length), frame in validate_frame(rows, run, seed, list(CONTROL+ARMS)).items():
            z[seed, mode, length] = frame
    return list(assess(indexed(folder, 2526), z))


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    if sys.argv[1:] == ["--forecast"]:
        print("first, queue", *forecast(root))
        for n in (26, 18):
            print(n, "checks, launches", *counts(n))
    else:
        writer = csv.writer(sys.stdout, lineterminator="\n")
        writer.writerow(HEADER.split())
        writer.writerows(review(root))
