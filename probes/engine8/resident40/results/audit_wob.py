"""Verify frozen WoB projections, cold engine time and the cost of loading."""
import json
from pathlib import Path

from audit_prefix import audit
from pipeline_cost import read
from project_prefix import measured
from project_wob import project
from verify import require, table


def streaks(folder):
    reference = {int(r["length"]): float(r["p95_ms"]) for r in read(folder, "combined-1880.csv")}
    fields = ("run length seed intervals prior_p95_ms above_prior_p95 longest_run "
              "rank_mean_min_ms rank_mean_max_ms mean_ms")
    requests = {(int(r["run"]), int(r["length"]), int(r["seed"])): r
                for r in read(folder, "requests.csv") if int(r["run"]) in (1879, 1880, 1972, 1973)}
    require(len(requests) == 32, "requests")
    for r in table(folder, "arrival-1973.csv", fields):
        key = r["run"], r["length"], r["seed"]
        req = requests.pop(key)
        require(float(req["mean_ms"]) == r["mean_ms"] and int(req["intervals"]) == r["intervals"],
                "mismatched request")
        require(r["prior_p95_ms"] == reference[r["length"]], "threshold")
        above, longest = r["above_prior_p95"], r["longest_run"]
        require(0 <= longest <= above <= r["intervals"] and (longest == 0) == (above == 0)
                and longest.is_integer() and above.is_integer(), "count")
        require(0 < r["rank_mean_min_ms"] <= r["mean_ms"] <= r["rank_mean_max_ms"], "range")
    require(not requests, "missing requests")


def report(folder):
    streaks(folder)
    batches = []
    for last in (1808, 1827, 1880, 1973):
        rows = read(folder, f"engine-queue-{last}.csv")
        require(len(rows) % 3 == 0 and int(rows[-1]["run"]) == last, "incomplete group")
        for i in range(0, len(rows), 3):
            batch = rows[i:i + 3]
            end = int(batch[2]["run"])
            pair = read(folder, f"combined-{end}.csv")
            require(all(r["first"] == batch[1]["run"] and r["second"] == batch[2]["run"]
                        for r in pair), "timing pair")
            measured(folder, end, int(batch[2]["build"]))
            batches.append(batch)
    estimate = project(folder)[1962]
    prev = measured(folder, 1880, 1862)
    result = measured(folder, 1973, 1962)
    gains = [1000 * (a - b) for a, b in zip(prev, result)]
    error = [g - obs for g, obs in zip(estimate["raw_us"], gains)]
    return dict(**audit(batches), actual_gain_us=[round(v, 3) for v in gains],
                prediction_minus_actual_gain_us=[round(v, 3) for v in error])


if __name__ == "__main__":
    print(json.dumps(report(Path(__file__).resolve().parent), indent=2, allow_nan=False))
