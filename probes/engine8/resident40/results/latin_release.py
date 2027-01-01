"""比较 W1 提前交付的首轮与同一设备库换位复测。"""
import csv
from pathlib import Path
import sys

from crossover import BUILDS
from latin import COLUMNS, load, report

BASE, B, C = 1965, 2265, 2267
SLOTS = (BASE, B, C, *range(2292, 2298))
SOURCES = (BASE, B, C, B, C, BASE, C, BASE, B)
ORDERS = {2276: [*BUILDS[:12], 2241, 2242, *range(2264, 2276)],
          2298: [*BUILDS[:11], *SLOTS]}


def balanced(folder):
    return report(load(folder, ORDERS), ORDERS, SLOTS, SOURCES)


if __name__ == "__main__":
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(COLUMNS)
    writer.writerows(balanced(Path(__file__).resolve().parent))


def forecast(folder):
    from project_prefix import measured
    from statistics import mean

    rows = [r for r in balanced(folder) if r[0] == B and r[3] == "mean"]
    baseline = measured(folder, 2006, BASE)
    for i, length in enumerate((128, 2048)):
        subset = [r for r in rows if r[2] == length]
        yield length, baseline[i], *(baseline[i] - mean(r[j] for r in subset) / 1000
                                      for j in (4, 5))
