"""比较紧凑单槽、双槽与原库在九个位置的复现情况。"""
import csv
from pathlib import Path
import sys

from crossover import BUILDS
from latin import COLUMNS, load, report

SLOTS = (2316, 2397, 2398, *range(2429, 2435))
SOURCES = (2316, 2397, 2398, 2397, 2398, 2316, 2398, 2316, 2397)
ORDERS = {2399: [*BUILDS[:12], 2265, 2316, *range(2387, 2399)],
          2435: [*BUILDS[:10], 1965, *SLOTS]}


def balanced(folder):
    return report(load(folder, ORDERS), ORDERS, SLOTS, SOURCES)


if __name__ == "__main__":
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(COLUMNS)
    writer.writerows(balanced(Path(__file__).resolve().parent))


def forecast(folder):
    """用 R2316 的两轮完整计时作为基准，按两类前序等权外推。"""
    from project_prefix import measured
    from statistics import mean

    rows = [r for r in balanced(folder) if r[0] == 2397 and r[3] == "mean"]
    for length, ms in zip((128, 2048), measured(folder, 2370, 2316), strict=True):
        subset = [r for r in rows if r[2] == length]
        yield length, ms, *(ms - mean(r[j] for r in subset) / 1000 for j in (4, 5))
