"""重放生产者变化对多轮 W2 和向量收件人的影响，并核对冻结的预测。"""
import csv
from itertools import product
from math import isfinite
from pathlib import Path
from statistics import mean
import sys

from verify import require

CUTS = (0, 4, 8, 12, 16, 20)
PLANS = (*(f"eight_{k}" for k in (0, 8, 16, 24, 32)), *(f"round_{k}" for k in CUTS),
         "round_8_12", "round_4_8_12", "distinct")
DELAYS = (.5, 1.5, 3., 5.)
HEADER = "plan sample length delay_us added_us w1_us saved_us"


def replay(shift, waits, floor=.42):
    """单个核。每轮输入为开始等待、结束等待、各上游原到达时间和改动量。"""
    require(floor >= 0 and isfinite(shift), "等待下界或初始偏移")
    for start, end, arrivals in waits:
        require(0 <= start <= end and arrivals and all(t <= end for t, _ in arrivals), "等待前驱")
        local = min(end, start+floor)
        baseline = max(local, max(t for t, _ in arrivals))
        proposed = max(local+shift, max(t+diff for t, diff in arrivals))
        shift = proposed-baseline
    return shift


def read(root):
    with (root / "split-2775.csv").open(newline="") as f:
        data = csv.DictReader(f)
        require(data.fieldnames == HEADER.split(), "场景字段")
        rows = {}
        for row in data:
            require(None not in row and None not in row.values(), "字段缺失")
            key = (row["plan"], row["sample"], int(row["length"]), float(row["delay_us"]),
                   float(row["added_us"]))
            value = float(row["w1_us"]), float(row["saved_us"])
            require(key not in rows and all(map(isfinite, value)), "重复或非有限")
            rows[key] = value
    require(set(rows) == set(product(PLANS, ("train", "test"), (128, 2048), DELAYS, (0, 1, 2))),
            "预测组合不全")
    for plan, sample, length, delay in product(PLANS, ("train", "test"), (128, 2048), DELAYS):
        values = [rows[plan, sample, length, delay, a] for a in (0, 1, 2)]
        require(len({r[0] for r in values}) == 1, "额外回传改变 W1")
        require(all(-.001 <= a[1]-b[1] <= 40.001 for a, b in zip(values, values[1:])), "传播范围")
        if plan == "round_12":
            require(values[0] == (0, 0), "基准未闭合")
    return rows


def compare(root):
    from flat_pairs import indexed
    rows = read(root)
    cases = indexed(root, 2788)
    for order, k in enumerate(CUTS):
        for length in (128, 2048):
            diffs, tails, gaps = [], [], []
            for (seed, _, l), z in cases.items():
                if seed not in (78, 80) or l != length:
                    continue
                copies = [z[2776+order], z[2782+order]]
                baseline = [z[2779], z[2785]]
                diffs.append(mean(x[0] for x in baseline)-mean(x[0] for x in copies))
                tails.append(mean(x[1] for x in baseline)-mean(x[1] for x in copies))
                gaps.append(abs(copies[0][0]-copies[1][0]))
            require(len(diffs) == 4, "留出配对")
            pred = rows[f"round_{k}", "test", length, 1.5, 0][1]
            yield (k, length, pred, round(mean(diffs), 3), round(mean(diffs)-pred, 3),
                   round(mean(tails), 3), round(mean(gaps), 3))


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    if sys.argv[1:] == ["--compare"]:
        out = csv.writer(sys.stdout, lineterminator="\n")
        out.writerow("rows length prediction_us measured_us residual_us p95_us copy_gap_us".split())
        out.writerows(compare(root))
    else:
        data = read(root)
        for name in PLANS:
            print(name, *(data[name, "test", l, 1.5, 0] for l in (128, 2048)))
