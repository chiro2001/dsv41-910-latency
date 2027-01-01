"""核对 W1 提前交付和统一表的换位预测、完整计时及首词时间。"""
import json
from math import isfinite
from pathlib import Path

from audit_prefix import audit
from audit_wob import cold_batches
from latin_release import forecast
from pipeline_cost import read
from project_prefix import LENGTHS, measured
from verify import require


def errors(baseline, actual, estimates):
    out = []
    for length, ref, ms, row in zip(LENGTHS, baseline, actual, estimates, strict=True):
        require((length, ref) == row[:2], "对照档位或基准不符")
        require(len(row) == 4 and all(isfinite(v) and v > 0 for v in [*row, ms]), "步时范围")
        out.append(dict(length=length, saved_us=round((ref-ms)*1000, 3),
                        screen_overestimate_us=round((ms-row[2])*1000, 3),
                        balanced_overestimate_us=round((ms-row[3])*1000, 3)))
    return out


def report(folder, finish=2304, build=2265, prior=2006, parent=1965, predict=forecast):
    actual = measured(folder, finish, build)
    prev = measured(folder, prior, parent)
    pairs = read(folder, f"combined-{finish}.csv")
    reference = read(folder, f"combined-{prior}.csv")
    results = errors(prev, actual, predict(folder))
    for r, old, ms, gains in zip(pairs, reference, actual, results, strict=True):
        require(abs(4661 / ms - float(r["norm_tps"])) < .0051, "归一吞吐")
        q = [float(r[f]) for f in ("p50_ms", "p95_ms", "p99_ms", "max_ms")]
        require(q == sorted(q) and q[0] > 0, "分位数")
        runs = {r["first"], r["second"]}
        tails = [x for x in read(folder, "latency-tails.csv")
                 if x["length"] == r["length"] and x["run"] in runs]
        require({x["run"] for x in tails} == runs and len(tails) == 2 and
                sum(int(x["above_8ms"]) for x in tails) == int(r["above_8ms"]), "慢步计数")
        reqs = [x for x in read(folder, "requests.csv")
                if x["length"] == r["length"] and x["run"] in runs]
        require(len(reqs) == 8 and {(x["run"], int(x["seed"])) for x in reqs} ==
                {(n, s) for n in runs for s in range(77, 81)}, "请求覆盖")
        require(abs(sum(float(x["ttft_ms"]) for x in reqs) / 8 - float(r["ttft_ms"])) < .000006,
                "首词时间")
        gains["ttft_added_ms"] = round(float(r["ttft_ms"]) - float(old["ttft_ms"]), 5)
        gains["p95_saved_us"] = round((float(old["p95_ms"]) - q[1])*1000, 3)
    return dict(**audit(cold_batches(folder, finish)), deltas=results)


if __name__ == "__main__":
    print(json.dumps(report(Path(__file__).resolve().parent), indent=2, allow_nan=False))
