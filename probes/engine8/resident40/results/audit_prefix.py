"""复核同一次完整验收的预测偏差、启动占比和计时范围。"""
from pathlib import Path
from math import isfinite
import json

from project_prefix import LENGTHS, measured, predict
from pipeline_cost import read, engine
from verify import require


def errors(base, measured_ms, rows):
    require([r["length"] for r in rows] == list(LENGTHS), "预测档位变化")
    out = []
    for ref, obs, pred in zip(base, measured_ms, rows, strict=True):
        quick, adj = pred["quick_us"], pred["expected_us"]
        require(all(isfinite(x) for x in (ref, obs, quick, adj)) and min(ref, obs) > 0,
                "非有限的预测或不合法的步时")
        require(abs(ref - adj / 1000 - pred["expected_ms"]) < 1e-6, "预测和基准不符")
        gain = (ref - obs) * 1000
        out.append(dict(length=pred["length"], measured_gain_us=round(gain, 3),
                        raw_error_us=round(quick - gain, 3),
                        corrected_error_us=round(adj - gain, 3)))
    return out


def audit(tasks):
    seen = set()
    for batch in tasks:
        require([r["mode"] for r in batch] == ["check", "on", "on"], "模式不符")
        builds = {r["build"] for r in batch}
        require(len(builds) == 1 and not seen.intersection(builds), "构建不符")
        runs = [int(r["run"]) for r in batch]
        require(runs[0] < runs[1] < runs[2], "验收次序不符")
        seen.update(builds)
    rows = [r for batch in tasks for r in batch]
    return dict(all_cold=engine(rows), on=engine([r for r in rows if r["mode"] == "on"]),
                latest=engine(tasks[-1]))


def report(folder):
    batches = []
    for end in (1808, 1827, 1880):
        rows = read(folder, f"engine-queue-{end}.csv")
        require(int(rows[-1]["run"]) == end and len(rows) % 3 == 0, "批次边界")
        for j in range(0, len(rows), 3):
            batch = rows[j:j + 3]
            finish = int(batch[-1]["run"])
            pair = read(folder, f"combined-{finish}.csv")
            require(all(r["first"] == batch[1]["run"] and r["second"] == batch[2]["run"]
                        for r in pair), "计时与任务不对应")
            measured(folder, finish, int(batch[-1]["build"]))
            batches.append(batch)
    frozen = predict(folder)
    require(str(frozen["build"]) == batches[-1][0]["build"]
            and frozen["build"] not in frozen["history"], "预测使用了被验收候选")
    return dict(**audit(batches),
                gain_errors=errors(measured(folder, 1781, frozen["reference"]),
                                   measured(folder, 1880, frozen["build"]),
                                   frozen["predictions"]))


if __name__ == "__main__":
    print(json.dumps(report(Path(__file__).resolve().parent), indent=2, allow_nan=False))
