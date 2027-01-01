"""Verify the published fan-in sensitivity summaries against the matching gate record."""
from pathlib import Path
from statistics import mean

from gate_timing import FLAGS, FRONT, INSIDE, records
from verify import require, table

COLUMNS = ("front_us last_fraction entry_us critical_fan_us after_us return_spread_us "
           "last_margin_us all_half_us all_one_us all_two_us one_shard_us wait_one_us post_one_us")


def verify_row(r, matching):
    require(all(r[k] >= 0 for k in COLUMNS.split()), "负数")
    require(r["front_us"] == matching["front_us"] and r["probe"] == matching["probe"], "跨帧")
    require(0 <= r["last_fraction"] <= 1, "比例")
    require(abs(r["entry_us"]+r["critical_fan_us"]+r["after_us"]-r["front_us"]) < 2.1e-6,
            "同一分片的三个阶段不闭合")
    require(0 <= r["all_half_us"] <= 20 and r["all_half_us"] <= r["all_one_us"] <= 40
            and r["all_one_us"] <= r["all_two_us"] <= 80, "同步前沿变化越界")
    require(r["one_shard_us"] <= r["all_one_us"] and
            max(r["wait_one_us"], r["post_one_us"]) <= 40, "局部窗口变化越界")


def report(folder):
    fields = [x+"_us" for x in FRONT+INSIDE]
    fields.insert(fields.index("last_margin_us"), "last_fraction")
    gates = records(table(folder, "gate-path-1893.csv", FLAGS+" ".join(fields)), True)
    fan = records(table(folder, "fan-sensitivity-1893.csv", FLAGS+COLUMNS), True)
    for key, row in fan.items():
        verify_row(row, gates[key])
    out = {}
    for length in (128, 2048):
        data = [fan[1862, length, seed, 1] for seed in (77, 79)]
        out[length] = {k: round(mean(x[k] for x in data), 6) for k in COLUMNS.split()}
    return out


if __name__ == "__main__":
    for length, values in report(Path(__file__).resolve().parent).items():
        print(length, values)
