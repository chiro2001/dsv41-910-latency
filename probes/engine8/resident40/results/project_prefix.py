"""用相同引擎基准的已验收组合，校正回放与完整步时的偏差。正数表示节省微秒。"""
from pathlib import Path
from statistics import median
from math import isfinite
import csv
import json

from calibrate import JOINT, RING
from compare import select, compare
from verify import require

HISTORY = ((1767, 1808, JOINT), (1810, 1827, RING))
PREFIX = (1866, 1867, 1868, 1869, 1874, 1875, 1876, 1877)
LENGTHS = (128, 2048)


def measured(folder, finish, build):
    with (folder / "decode.csv").open(encoding="utf-8", newline="") as f:
        independent = {(int(v["run"]), int(v["length"])): v for v in csv.DictReader(f)}
    with (folder / f"combined-{finish}.csv").open(encoding="utf-8", newline="") as f:
        pair = list(csv.DictReader(f))
    require([int(v["length"]) for v in pair] == list(LENGTHS), "缺少测量档位")
    require(len({v["first"] for v in pair}) == 1, "合并输入不一致")
    result = []
    for v, length in zip(pair, LENGTHS, strict=True):
        lo, hi = int(v["first"]), int(v["second"])
        require(lo < hi == finish, "复测编号")
        rows = [independent[n, length] for n in (lo, hi)]
        require(all(int(r["build"]) == build for r in rows), "复测未使用同一构建")
        count = sum(int(r["intervals"]) for r in rows)
        require(count == int(v["intervals"]) > 0, "样本量变化")
        avg = sum(int(r["intervals"]) * float(r["mean_ms"]) for r in rows) / count
        ms = float(v["mean_ms"])
        require(ms > 0 and abs(avg - ms) <= .00001001, "汇总均值不闭合")
        result.append(ms)
    return result


def paired(frames, build, runs):
    require({key[0] for key in frames} == set(runs) and len(runs) == len(set(runs)), "快测批次")
    require(all(build in x and 1686 in x for x in frames.values()), "缺少同帧配对")
    seeds, gains, worst = compare(frames, 1686, build)
    require(seeds == [77, 78, 79, 80], "需要四个种子")
    return [(gains[j]+gains[j+2])/2 for j in (0, 1)], worst


def correct(gain, biases):
    require(len(biases) >= 2 and all(isfinite(v) for v in [gain, *biases]), "校准证据")
    variants = [gain-b for b in biases]
    return dict(expected_us=round(median(variants), 3),
                scenarios_us=[round(v, 3) for v in variants])


def predict(folder):
    base = measured(folder, 1781, 1686)
    residuals = [[], []]
    for build, finish, runs in HISTORY:
        observed = measured(folder, finish, build)
        quick, _ = paired(select(folder, runs), build, runs)
        for i in (0, 1):
            residuals[i].append(quick[i] - 1000*(base[i]-observed[i]))
    gains, worst = paired(select(folder, PREFIX), 1862, PREFIX)
    cases = []
    for i, length in enumerate(LENGTHS):
        adj = correct(gains[i], residuals[i])
        cases.append(dict(length=length, quick_us=round(gains[i], 3),
                          expected_ms=round(base[i] - adj["expected_us"]/1000, 6), **adj))
    return dict(build=1862, reference=1686, history=[r[0] for r in HISTORY],
                worst_mean_us=round(worst[0], 3), worst_p95_us=round(worst[1], 3),
                predictions=cases)


if __name__ == "__main__":
    print(json.dumps(predict(Path(__file__).resolve().parent), indent=2, allow_nan=False))
