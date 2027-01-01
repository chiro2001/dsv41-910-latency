"""复算 R2004 至 R3012 的阶段收尾。R2004 校验在上次暂停前已经完成。"""
from collections import defaultdict
from pathlib import Path
from statistics import median, mean
import csv
import json
import sys

import draft_arrival
import operation_pairs
import release_cost
from audit_flat import sender_report
from first_rank import verify_rows
from pipeline_cost import read, engine
from verify import require, check_quick

ENGINES = (2006, 2304, 2370, 2441, 2616, 2888)
PROFILES = {2475, 2916}
COLUMNS = ("first last builds diagnostic calls wait_s submit_first_s start_first_s "
           "start_final_s active_s warm_seed_s")


def numbers(folder, stem):
    return sorted(n for p in folder.glob(stem+"-[0-9]*.csv")
                  if 2004 < (n := int(p.stem.split("-")[-1])) <= 3012)


def timing(folder):
    groups = numbers(folder, "queue")
    require(groups == numbers(folder, "first-rank") and len(groups) == 66, "队列覆盖")
    seen = set()
    for n in groups:
        first, = verify_rows(folder, n)
        batch = read(folder, f"queue-{n}.csv")
        require(first["run"] == n-3 and len(batch) == 4, "四个种子")
        for j, entry in enumerate(batch):
            run = n-3+j
            require(int(entry["run"]) == run and int(entry["builds"]) == first["builds"]
                    and entry["verify"] == "fast" and int(entry["seeds"]) == 1, "队列配置")
            if n not in PROFILES:
                seen.add(run)
                rows = read(folder, f"quick-{run}.csv")
                require(len(rows) == 4*first["builds"] and
                        len({int(x["build"]) for x in rows}) == first["builds"], "计时覆盖")
        yield (n-3, n, int(first["builds"]), int(n in PROFILES), sum(int(x["calls"]) for x in batch),
               *(first[k] for k in COLUMNS.split()[5:-1]), median(float(x["batch_s"]) for x in batch[1:]))
    require(seen == set(numbers(folder, "quick")), "快测批次缺失")


def operations(folder):
    pairs, groups = [], defaultdict(list)
    jobs = set()
    for n in numbers(folder, "operations"):
        rows = read(folder, f"operations-{n}.csv")
        starts = sorted({int(r["start"]) for r in rows})
        require(starts[-1]+3 == n and not jobs.intersection(starts), "操作编号")
        jobs.update(starts)
        expected = [[str(x) for x in row] for s in starts for row in operation_pairs.collect(folder, s)]
        require([list(r.values()) for r in rows] == expected, "单操作配对复算")
        for r in rows:
            pairs.append(r)
            groups[r["start"], r["operation"], r["variant"]].append(float(r["mean_us"]))
    both = [r for r in pairs if r["wins"] == r["p95_wins"] == "16"]
    return dict(batches=len(jobs), pairs=len(pairs), options=len(groups),
                flip=sum(min(x) < 0 < max(x) for x in groups.values()),
                flip5=sum(min(x) < -5 and max(x) > 5 for x in groups.values()),
                both=len(both), slower=sum(float(r["parent_us"]) < 0 for r in both))


def summary(folder):
    check_quick(folder)
    data = list(timing(folder))
    saved = read(folder, "turnaround-3012.csv")
    require([list(r.values()) for r in saved] == [[str(v) for v in r] for r in data], "汇总文件")
    rows = [dict(zip(COLUMNS.split(), row, strict=True)) for row in data]
    require(len(list(draft_arrival.report(folder))) == 8, "草稿计时")
    cold = [v for n in ENGINES for v in read(folder, f"engine-queue-{n}.csv")]
    require(len(cold) == 18 and int(cold[0]["run"]) == 2004, "引擎计时")
    report = sender_report(folder)
    drafts = read(folder, "draft-checks.csv")
    for r in cold:
        entry, = [x for x in drafts if x["run"] == r["run"]]
        require(entry["matched_outputs"] == "37" and entry["resident"] == r["build"]
                and (entry["reference"] == "1") == (r["mode"] == "check"), "配对核验")
    old, safe, new = [read(folder, f"combined-{n}.csv") for n in (1880, 2441, 2888)]
    def delta(base, name, factor):
        return [round(factor*(float(b[name])-float(a[name])), 5) for a, b in zip(base, new, strict=True)]
    def stats(group):
        def med(k):
            return round(median(r[k] for r in group), 6)
        return dict(groups=len(group), calls=sum(r["calls"] for r in group),
                    total_s=round(sum(r["active_s"] for r in group), 3),
                    submitted_under_60=sum(r["submit_first_s"] < 60 for r in group),
                    start_under_60=sum(r["start_first_s"] < 60 for r in group),
                    **{k: med(k) for k in COLUMNS.split()[5:]})
    errors = list(release_cost.output(release_cost.compare(folder)))
    require(errors == [list(r.values()) for r in release_cost.table(
        folder, "forecast-test-2932.csv", release_cost.COMP)], "测前预测复算")
    held = [r for r in errors if r[1] != 12]
    require(len(held) == 20, "放行阈值留出集")
    mae = {name: round(mean(abs(r[j]) for r in held), 2)
           for j, name in enumerate(("old", "base", "diagnostic", "scaled"), 5)}
    return dict(historical_us=delta(old, "mean_ms", -1000), safe_us=delta(safe, "mean_ms", -1000),
                safe_p95_us=delta(safe, "p95_ms", -1000), historical_ttft_ms=delta(old, "ttft_ms", 1),
                tps_gain=delta(old, "norm_tps", 1), last=report["deltas"],
                all=stats(rows), plain=stats([r for r in rows if not r["diagnostic"]]),
                narrow=stats([r for r in rows if r["builds"] == 18]),
                wide=stats([r for r in rows if r["builds"] == 26]),
                engines=engine(cold[1:]), latest=report["latest"], operations=operations(folder), mae=mae)


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    if sys.argv[1:] == ["--csv"]:
        w = csv.writer(sys.stdout, lineterminator="\n")
        w.writerow(COLUMNS.split())
        w.writerows(list(timing(root)))
    else:
        require(not sys.argv[1:], "未知参数")
        print(json.dumps(summary(root), indent=2, allow_nan=False))
