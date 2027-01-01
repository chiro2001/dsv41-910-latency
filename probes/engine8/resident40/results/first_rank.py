"""Estimate time to a first ranking from a ready build set and one busy device lane."""
import argparse
import json
from math import isfinite
from pathlib import Path
from statistics import mean, median

from queue_cost import batch, fit, predict
from verify import require, table

COLUMNS = ("run last builds to_ready_s wait_s start_to_launch_s launch_first_s "
           "start_first_s submit_first_s start_final_s active_s")
TRAIN_END = 1841


def verify_rows(folder):
    rows = table(folder, "first-rank-1970.csv", COLUMNS)
    previous = 0
    for r in rows:
        start, end = r["run"], int(r["last"])
        require(r["last"] == end and previous < start <= end, "重复或乱序")
        group = batch(folder, end, single=start == end)
        first, last = group[0], group[-1]
        require(first["run"] == start and first["builds"] == r["builds"], "首批错配")
        require(all(v >= 0 for v in r.values()), "负时长")
        require(abs(r["start_to_launch_s"] + r["launch_first_s"] - r["start_first_s"]) <= 2e-6,
                "启动到首次反馈的时间不闭合")
        require(abs(r["start_first_s"] + r["to_ready_s"] + r["wait_s"] - r["submit_first_s"]) <= 2e-6,
                "提交到首次反馈的时间不闭合")
        require(0 < first["worker_cumulative_s"] <= r["launch_first_s"]
                and r["start_first_s"] <= r["start_final_s"]
                and r["start_final_s"] < first["queue_wall_s"] + r["start_to_launch_s"]
                and r["start_to_launch_s"] + first["queue_wall_s"] <= r["active_s"], "时间越界")
        elapsed = last["worker_cumulative_s"] - first["worker_cumulative_s"]
        require(abs(r["start_final_s"] - r["start_first_s"] - elapsed) < 0.05, "反馈时钟不符")
        r["batch_s"] = first["batch_s"]
        previous = end
    require(len(rows) == 24 and previous == 1970, "任务集变化")
    return rows


def model(folder, rows):
    train = [r for r in rows if r["last"] <= TRAIN_END]
    require(len(train) == 12, "校准样本")
    return dict(cost=fit(folder),
                ready=median(r["to_ready_s"] for r in train),
                setup=median(r["start_first_s"] - r["batch_s"] for r in train))


def estimate(m, width, busy=0.0):
    """Busy is the time until the device lane is free, measured at submission."""
    require(isfinite(busy) and busy >= 0, "等待时间")
    require(type(width) is int and 14 <= width <= 24 and width % 2 == 0, "适用范围为 14 至 24 个偶数构建")
    row = predict(m["cost"], [width])["rows"][0]
    first = row["batch_s"] + m["setup"]
    start = max(m["ready"], busy)
    return dict(queue_after_ready_s=start - m["ready"], start_first_s=first,
                submit_first_s=start + first, next_hot_s=row["hot_s"])


def report(folder, busy):
    rows = verify_rows(folder)
    m = model(folder, rows)
    held = [r for r in rows if r["last"] > TRAIN_END]
    errors = [abs(estimate(m, int(r["builds"]))["start_first_s"] - r["start_first_s"]) for r in held]
    return dict(held=len(held), setup_s=m["setup"], median_prep_s=m["ready"],
                mean_absolute_error_s=mean(errors), max_absolute_error_s=max(errors),
                estimates={w: estimate(m, w, busy) for w in range(14, 25, 2)})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--busy", type=float, default=0.0, help="提交时前序作业距释放设备的预计秒数")
    print(json.dumps(report(Path(__file__).resolve().parent, p.parse_args().busy), indent=2))
