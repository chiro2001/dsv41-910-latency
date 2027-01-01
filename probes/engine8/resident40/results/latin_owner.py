"""位置平衡后复核统一 W1 表与原位分片。"""
import csv
from pathlib import Path
import sys
from latin import COLUMNS, load, report
from owner_layout import ORDER

SLOTS = (2265, 2316, 2312, *range(2322, 2328))
SOURCES = (2265, 2316, 2312, 2316, 2312, 2265, 2312, 2265, 2316)
ORDERS = {2317: ORDER, 2328: [*ORDER[:10], 1965, *SLOTS]}


def balanced(folder):
    return report(load(folder, ORDERS), ORDERS, SLOTS, SOURCES)


if __name__ == "__main__":
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(COLUMNS)
    writer.writerows(balanced(Path(__file__).resolve().parent))


def forecast(folder):
    """用 R2265 的两轮完整计时作为基准，按两类前序等权外推。"""
    from project_prefix import measured
    from statistics import mean

    rows = [r for r in balanced(folder) if r[0] == 2316 and r[3] == "mean"]
    for length, ms in zip((128, 2048), measured(folder, 2304, 2265), strict=True):
        subset = [r for r in rows if r[2] == length]
        yield length, ms, *(ms - mean(r[j] for r in subset) / 1000 for j in (4, 5))
