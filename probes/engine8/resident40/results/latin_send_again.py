"""比较两个候选和双片 W1 基准在九位置轮换后的同帧差值。"""
import csv
from pathlib import Path
import sys

from crossover import BUILDS
from latin import COLUMNS, load, report

SLOTS = (2525, 2723, 2717, *range(2876, 2882))
SOURCES = (2525, 2723, 2717, 2723, 2717, 2525, 2717, 2525, 2723)
ORDERS = {2729: [600, 813, 1030, 1503, 1642, 2525, *range(2717, 2729)],
          2882: [*BUILDS[:10], 1965, *SLOTS]}


def balanced(folder):
    return report(load(folder, ORDERS), ORDERS, SLOTS, SOURCES)


if __name__ == "__main__":
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(COLUMNS)
    writer.writerows(balanced(Path(__file__).resolve().parent))


def forecast(folder, target=2717):
    """用 R2525 的两轮完整计时作为基准，按两类前序等权外推。"""
    from project_prefix import measured
    from statistics import mean

    rows = [r for r in balanced(folder) if r[0] == target and r[3] == "mean"]
    for length, ms in zip((128, 2048), measured(folder, 2616, 2525), strict=True):
        subset = [r for r in rows if r[2] == length]
        yield length, ms, *(ms - mean(r[j] for r in subset) / 1000 for j in (4, 5))
