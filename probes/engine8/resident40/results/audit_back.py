"""复核 R1965 的两轮完整计时、回放预测误差和排队开销。"""
import json
from pathlib import Path

from audit_prefix import audit
from audit_wob import cold_batches
from pipeline_cost import read
from project_back import project
from project_prefix import measured
from verify import require


def report(folder):
    actual = measured(folder, 2006, 1965)
    frozen = project(folder)
    rows = read(folder, "combined-2006.csv")
    for r, t in zip(rows, actual, strict=True):
        require(abs(4661 / t - float(r["norm_tps"])) < .0051, "归一吞吐")
        quantiles = [float(r[f]) for f in ("p50_ms", "p95_ms", "p99_ms", "max_ms")]
        require(quantiles == sorted(quantiles) and quantiles[0] > 0, "分位数")
        tails = [x for x in read(folder, "latency-tails.csv")
                 if x["length"] == r["length"] and x["run"] in (r["first"], r["second"])]
        require(len(tails) == 2 and sum(int(x["above_8ms"]) for x in tails) == int(r["above_8ms"]),
                "慢步计数")
    batches = cold_batches(folder, 2006)
    result = audit(batches)
    for build, end in ((1862, 1880), (1962, 1973)):
        prev = measured(folder, end, build)
        gain = [1000 * (p - t) for p, t in zip(prev, actual, strict=True)]
        err = [x - y for x, y in zip(frozen[build]["gain_us"], gain, strict=True)]
        result[build] = dict(saved_us=[round(v, 3) for v in gain],
                             overestimate_us=[round(v, 3) for v in err])
    return result


if __name__ == "__main__":
    print(json.dumps(report(Path(__file__).resolve().parent), indent=2, allow_nan=False))
