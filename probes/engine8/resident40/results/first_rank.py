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


def verify_rows(folder, through=1970):
    require(type(through) is int and through >= 1970, "截止批次")
    rows = table(folder, f"first-rank-{through}.csv", COLUMNS)
    previous = 0 if through == 1970 else 1970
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
    require(previous == through and (through != 1970 or len(rows) == 24), "任务集变化")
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


def validate_later(folder, through, busy=0.0):
    """Score a later measurement without refitting to it. Busy is a submission-time forecast."""
    require(through > 1970, "只能留出原始样本之后的任务")
    m = model(folder, verify_rows(folder))
    results = []
    for row in verify_rows(folder, through):
        forecast = estimate(m, int(row["builds"]), busy)
        results.append(dict(run=row["run"], wait_s=row["wait_s"],
                            start_first_s=row["start_first_s"],
                            submit_first_s=row["submit_first_s"],
                            start_error_s=forecast["start_first_s"] - row["start_first_s"],
                            submit_error_s=forecast["submit_first_s"] - row["submit_first_s"]))
    return results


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
    p.add_argument("--validate", type=int, help="用固定模型核对后续任务，给出表名末尾的批次编号")
    args = p.parse_args()
    folder = Path(__file__).resolve().parent
    result = (report(folder, args.busy) if args.validate is None
              else validate_later(folder, args.validate, args.busy))
    print(json.dumps(result, indent=2))
