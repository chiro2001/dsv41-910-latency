"""按完整轮换、逐位检查和队列固定开销估计快测墙钟。只拟合单种子双长度。"""
import argparse
import csv
import json
from math import isfinite
from pathlib import Path
from statistics import median

TRAIN = (1744, 1752, 1758)
FIELDS = ("run position builds seeds verify calls batch_s worker_cumulative_s "
          "before_after_s measure_s remainder_s queue_wall_s").split()


def need(condition, reason):
    if not condition:
        raise ValueError(reason)


def counts(n):
    need(type(n) is int and 4 <= n <= 32, "构建数超出允许范围")
    rounds = n if n % 2 == 0 else n * 2
    # 两个长度，两个前驱条件，每轮有一次不计时的前驱调用。
    return 4 * n, 2 * rounds * (2 * n + 1)


def batch(folder, end, *, single=False):
    with (folder / f"queue-{end}.csv").open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        need(reader.fieldnames == FIELDS, "列名")
        rows = [{k: (v if k == "verify" else int(v) if k in FIELDS[:6] else float(v))
                 for k, v in line.items()} for line in reader]
    need((len(rows) == 1 if single else len(rows) >= 2) and rows[-1]["run"] == end, "不完整队列")
    need(len({row["queue_wall_s"] for row in rows}) == 1, "整组墙钟不一致")
    prior = 0.
    for i, row in enumerate(rows, 1):
        need(row["position"] == i and row["run"] == end - len(rows) + i, "次序错误")
        need(row["seeds"] == 1 and row["calls"] == 2 + sum(counts(row["builds"])),
             "模型仅支持单种子双长度完整轮换")
        need(all(isfinite(row[k]) and row[k] > 0 for k in FIELDS[6:]), "时间非法")
        need(abs(sum(row[k] for k in FIELDS[8:11]) - row["batch_s"]) <= .000003, "阶段不闭合")
        need(prior + row["batch_s"] <= row["worker_cumulative_s"] + .000003, "累计时间错误")
        prior = row["worker_cumulative_s"]
    need(prior < rows[0]["queue_wall_s"], "整组墙钟过短")
    return rows


def fit(folder):
    groups = [batch(folder, n) for n in TRAIN]
    rows = [r for group in groups for r in group if r["verify"] == "fast"]
    hot = [r for r in rows if r["position"] > 1]
    need({r["builds"] for r in hot} == {16, 22}, "热批校准范围变化")
    fixed = median(r["remainder_s"] for r in hot)
    return dict(
        check_s=median(r["before_after_s"] / counts(r["builds"])[0] for r in rows),
        launch_s=median(r["measure_s"] / counts(r["builds"])[1] for r in rows),
        fixed_s=fixed,
        first_extra_s=median(r["remainder_s"] - fixed for r in rows if r["position"] == 1),
        outer_s=median(g[0]["queue_wall_s"] - sum(r["batch_s"] for r in g) for g in groups),
    )


def predict(model, widths):
    need(bool(widths), "没有任务")
    need(all(0 < x < 100 for x in model.values()), "无效参数")
    out = []
    for i, n in enumerate(widths):
        checks, launches = counts(n)
        check = model["check_s"] * checks
        measure = model["launch_s"] * launches
        hot = check + measure + model["fixed_s"]
        out.append(dict(builds=n, checks=checks, launches=launches, check_s=check, measure_s=measure,
                        hot_s=hot, batch_s=hot + (0 if i else model["first_extra_s"])))
    return dict(rows=out, queue_wall_s=model["outer_s"] + sum(r["batch_s"] for r in out))


def score(model, group):
    need(all(r["verify"] == "fast" and r["run"] > max(TRAIN) for r in group), "保留集错误")
    expected = predict(model, [r["builds"] for r in group])
    return dict(batch_error_s=[p["batch_s"] - r["batch_s"] for p, r in zip(expected["rows"], group)],
                wall_error_s=expected["queue_wall_s"] - group[0]["queue_wall_s"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--widths", type=int, nargs="+", default=[20] * 4)
    parser.add_argument("--holdout", type=int)
    parser.add_argument("--single", action="store_true", help="留出组必须是独立进程内的单批")
    a = parser.parse_args()
    model = fit(a.folder)
    result = dict(model=model, estimate=predict(model, a.widths))
    if a.holdout:
        result["holdout"] = score(model, batch(a.folder, a.holdout, single=a.single))
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
