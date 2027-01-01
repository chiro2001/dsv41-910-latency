"""比较门控两片分开、合并装入与原库在九个位置的复现情况。"""
import csv
from pathlib import Path
import sys

from crossover import BUILDS
from latin import COLUMNS, load, report

SLOTS = (2397, 2452, 2453, *range(2562, 2568))
SOURCES = (2397, 2452, 2453, 2452, 2453, 2397, 2453, 2397, 2452)
ORDERS = {2454: [*BUILDS[:12], 2316, 2397, *range(2442, 2454)],
          2568: [*BUILDS[:10], 1965, *SLOTS]}


def balanced(folder):
    return report(load(folder, ORDERS), ORDERS, SLOTS, SOURCES)


if __name__ == "__main__":
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(COLUMNS)
    writer.writerows(balanced(Path(__file__).resolve().parent))


def forecast(folder):
    """用 R2397 的两轮完整计时作为基准，按两类前序等权外推。"""
    from project_prefix import measured
    from statistics import mean

    rows = [r for r in balanced(folder) if r[0] == 2453 and r[3] == "mean"]
    for length, ms in zip((128, 2048), measured(folder, 2441, 2397), strict=True):
        subset = [r for r in rows if r[2] == length]
        yield length, ms, *(ms - mean(r[j] for r in subset) / 1000 for j in (4, 5))
