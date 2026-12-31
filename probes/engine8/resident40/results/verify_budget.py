"""核对同批次的阶段时标、假定资源预算和重选最慢路的敏感性。"""
from pathlib import Path
from statistics import mean

from verify import require, table
from verify_stages import PARTS, check_stages


PHASES = "projection index attention gate experts".split()
CHANNELS = "weight_hbm_us mte2_us mte1_us vector_us link_us cube_us".split()


def check_budget(folder, run):
    fields = "run probe build detailed length seed plain_us instrumented_us span_mean_us span_max_us "
    stages = table(folder, f"stages-{run}.csv", fields + " ".join(PARTS))
    grouped = {}
    for r in stages:
        key = r["probe"], r["build"], r["length"]
        grouped.setdefault(key, []).append(r)
    header = "run probe build length phase mean_us slow_lane_us saved_10pct_us min_saved_us "
    rows = table(folder, f"budget-{run}.csv", header + " ".join(CHANNELS) + " parallel_us residual_us")
    remaining = {(k, i) for k in grouped for i in range(1, len(PHASES)+1)}
    for row in rows:
        k = row["probe"], row["build"], row["length"]
        i = row["phase"]
        require(row["run"] == run and (k, i) in remaining, (run, k, i))
        remaining.remove((k, i))
        column = PHASES[int(i)-1] + "_us"
        measured = mean(s[column] for s in grouped[k])
        require(abs(row["mean_us"] - measured) < .000051, (k, column))
        require(all(row[name] >= 0 for name in CHANNELS), (k, "resource"))
        # 每层分别取最大值，再对路与回放求均值。资源均值的最大值只提供下界。
        loads = [row[name] for name in CHANNELS]
        parallel = row["parallel_us"]
        require(max(loads) <= parallel + .0001 and parallel <= sum(loads) + .0004, (k, "parallel"))
        require(abs(parallel + row["residual_us"] - measured) < .00011, (k, "residual"))
        # 每次都允许瓶颈切换，节省不会超过原最慢路的局部改变量。
        require(0 <= row["min_saved_us"] <= row["saved_10pct_us"] <=
                row["slow_lane_us"] * .1 + .00006, (k, "gain"))
    require(not remaining, remaining)
    return len(rows)


def verify(folder):
    batches = {int(f.stem.split("-")[1]) for f in folder.glob("stages-*.csv")}
    require(batches and batches == {int(f.stem.split("-")[1]) for f in folder.glob("windows-*.csv")}, "时标缺失")
    stages = {run: check_stages(folder, run) for run in sorted(batches)}
    budgets = {}
    for file in sorted(folder.glob("budget-*.csv")):
        run = int(file.stem.split("-")[1])
        require(run in stages, run)
        budgets[run] = check_budget(folder, run)
    require(1566 in budgets, "缺失资源预算")
    return stages, budgets


if __name__ == "__main__":
    print("分段、等待和资源预算行数", *verify(Path(__file__).resolve().parent))
