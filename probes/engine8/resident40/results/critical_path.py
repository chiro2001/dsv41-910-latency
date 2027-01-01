"""复核同次同路逐核诊断的覆盖、时间闭合和等待敏感性。"""
from pathlib import Path
from statistics import mean

from verify import require, table

BASE = "run probe build length seed "
SEG = "entry_us projection_us index_us attention_us handoff_us gate_us join_us experts_us exit_us gap_us"
GATE = "front_us sync1_us project_us sync2_us route_us"
EXPERT = "w1_us after_w1_us exit_us prep_us finish_us cube_last cube_margin_us "
FIELDS = {
    "entry": "first_us remaining_us cap_half_us cap_one_us uncapped_us",
    "segments": "plain_us probe_us mean_us slow_rank_us " + SEG,
    "route": GATE + " fan_us top6_us top6_last top6_margin_us fan_margin_us",
    "activation": EXPERT + "avg_wait_us max_wait_us all_us first_us later_us half_us",
    "up": EXPERT + "mask_us full_us tail_us rem0_us rem1_us rem2_us rem3_us",
}
SEEDS = (79, 77, 78, 80)


def index(rows, probes):
    expect = {(2472+i, p, 2397, length, seed)
              for i, seed in enumerate(SEEDS) for p in probes for length in (128, 2048)}
    out = {}
    for r in rows:
        key = tuple(r[k] for k in BASE.split())
        require(key in expect, "探针或路由批次错位")
        expect.remove(key)
        out[key] = r
    require(not expect, "缺少探针数据")
    return out


def closes(row, parts, total):
    require(abs(sum(row[k] for k in parts.split()) - total) < .000007, "同路跨度未闭合")


def verify(data):
    spans = index(data["segments"], range(2468, 2472))
    control = {}
    for (n, _, _, length, _), r in spans.items():
        require(control.setdefault((n, length), r["plain_us"]) == r["plain_us"], "对照改变")
        require(0 < r["mean_us"] <= r["slow_rank_us"] and r["probe_us"] > 0 and r["plain_us"] > 0,
                "调用时长")
        require(all(r[k] >= 0 for k in SEG.split()), "负跨度")
        closes(r, SEG, r["mean_us"])
    for probe, name in enumerate(("route", "activation", "up"), 2469):
        for key, r in index(data[name], [probe]).items():
            s = spans[key]
            if name == "route":
                closes(r, GATE, s["gate_us"])
                require(0 <= r["top6_last"] <= 1 and 0 <= r["top6_us"] <= r["route_us"]
                        and min(r["fan_margin_us"], r["top6_margin_us"]) >= 0, "路由分段")
                continue
            closes(r, "w1_us after_w1_us exit_us", s["experts_us"])
            require(0 <= r["cube_last"] <= 1 and r["cube_margin_us"] >= 0, "末核分工")
            if name == "up":
                closes(r, "rem0_us rem1_us rem2_us rem3_us", r["tail_us"])
                require(0 <= r["mask_us"] + r["full_us"] + r["tail_us"] <= r["w1_us"]+.000003,
                        "W1 读入、完整波和尾波")
            else:
                require(0 <= r["avg_wait_us"] <= r["max_wait_us"], "逐核等待")
                require(0 <= min(r["first_us"], r["later_us"], r["half_us"])
                        and max(r["first_us"], r["later_us"], r["half_us"]) <= r["all_us"]
                        and r["all_us"] <= r["cube_margin_us"], "等待缩短的单调性")
    detail = index(data["route"], [2469])
    for key, r in index(data["entry"], [2469]).items():
        closes(r, "first_us remaining_us", detail[key]["fan_us"])
        require(0 <= r["cap_half_us"] <= 19.500001 and
                r["cap_half_us"] <= r["cap_one_us"] <= 39.000001 and
                r["cap_one_us"] <= r["uncapped_us"] <= detail[key]["fan_margin_us"],
                "首层外的敏感性")
    return spans


def read(folder):
    return {k: table(folder, k+"-2475.csv", BASE+f) for k, f in FIELDS.items()}


def report(folder):
    data = read(folder)
    verify(data)
    for name, rows in data.items():
        for length in (128, 2048):
            for probe in sorted(set(r["probe"] for r in rows)):
                bucket = [r for r in rows if r["length"] == length and r["probe"] == probe]
                yield name, int(probe), length, {k: round(mean(r[k] for r in bucket), 3)
                                               for k in FIELDS[name].split()}


if __name__ == "__main__":
    for row in report(Path(__file__).resolve().parent):
        print(*row)
