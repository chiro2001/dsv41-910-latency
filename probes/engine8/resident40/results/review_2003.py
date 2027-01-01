"""对照两次收尾的完整步时，复算常驻快测批次与反馈时间。"""
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

from audit_wob import report
from first_rank import verify_rows
from pipeline_cost import read
from project_prefix import measured
from verify import check_quick, require

BEGIN, END = 1736, 2003
COLD = ((1692, 1642), (1781, 1686), (1808, 1767), (1827, 1810), (1880, 1862), (1973, 1962))


def timing(folder):
    check_quick(folder)
    groups, seen, builds, calls = {}, set(), set(), 0
    hot = defaultdict(list)
    for file in sorted(folder.glob("queue-[0-9]*.csv")):
        end = int(file.stem.split("-")[1])
        if not BEGIN <= end <= END:
            continue
        batch = read(folder, file.name)
        require(int(batch[-1]["run"]) == end, "批次结尾")
        require(len({row["queue_wall_s"] for row in batch}) == 1, "墙钟不一致")
        for pos, row in enumerate(batch, 1):
            run = int(row["run"])
            width = int(row["builds"])
            require(run == end - len(batch) + pos and int(row["position"]) == pos
                    and run not in seen, "批次不连续或重复")
            seen.add(run)
            entries = read(folder, f"quick-{run}.csv")
            require(all(int(r["run"]) == run for r in entries), "快测文件与队列不符")
            ids = {int(r["build"]) for r in entries}
            require(len(ids) == width and len(entries) == 4 * width * int(row["seeds"]),
                    "候选或条件有缺失")
            builds.update(i for i in ids if 1692 < i <= END)
            calls += int(row["calls"])
            if pos > 1 and row["verify"] == "fast" and int(row["seeds"]) == 1:
                hot[width].append(float(row["batch_s"]))
        groups[end] = float(batch[0]["queue_wall_s"])
    frames = [r for end in (1970, 1983, 2003) for r in verify_rows(folder, end)]
    require(len(frames) == len(groups) - 2 and
            {int(r["last"]) for r in frames} == set(groups) - {1740, 1744}, "缺少队列记录")
    out = dict(groups=len(groups), batches=len(seen), calls=calls, new_builds=len(builds),
               wall_s=round(sum(groups.values()), 3), feedback_groups=len(frames))
    for k in ("start_first_s", "submit_first_s", "wait_s"):
        values = [r[k] for r in frames]
        out[k] = dict(median=round(median(values), 4), maximum=round(max(values), 4),
                      under_60=sum(v < 60 for v in values))
    out["hot_medians_s"] = {k: round(median(v), 3) for k, v in sorted(hot.items())}
    return out


def summary(folder):
    data = {build: measured(folder, end, build) for end, build in COLD}
    prev = data[1642]
    selected = []
    for _, build in COLD[1:]:
        if all(x < y for x, y in zip(data[build], prev, strict=True)):
            selected.append(build)
            prev = data[build]
    return dict(quick=timing(folder), engine=report(folder)["all_cold"], pooled_ms=data,
                dual_improvements=selected,
                saved_us=[round(1000 * (a - b), 2) for a, b in zip(data[1642], prev)])


if __name__ == "__main__":
    print(json.dumps(summary(Path(__file__).resolve().parent), indent=2))
