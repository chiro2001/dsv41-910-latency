"""用已发布的分组数据核对诊断开销和同路边界。"""
import json
from pathlib import Path
from statistics import mean

from verify import table, require

BUILDS = (1642, 1686, 1810, 1862)
FLAGS = "run probe build length seed "
WHOLE = "entry projection index attention handoff gate join experts exit gap".split()
FRONT = "front sync1 project sync2 route".split()
INSIDE = ("join wob fan collapse logits shared mixer pack top6_ready top6_end top6 "
          "last_margin mask0 first_product w1 experts").split()


def records(rows, detail):
    keys = {}
    for x in rows:
        case = x["build"], x["length"], x["seed"]
        require(x["run"] == 1893 and case[0] in BUILDS, "构建号")
        d = 1 if detail else x["detailed"]
        require(d in (0, 1) and x["probe"] == 1881 + 8*d + BUILDS.index(case[0]), "诊断版本")
        k = (*case, d)
        require(k not in keys, "重复")
        keys[k] = x
    expected = {(b, n, s, d) for b in BUILDS for n in (128, 2048)
                for s in (77, 79) for d in ([1] if detail else [0, 1])}
    require(keys.keys() == expected, "档位不完整")
    return keys


def check(spans, paths):
    groups = records(spans, False)
    detail = records(paths, True)
    for k, x in groups.items():
        require(min(x["plain_us"], x["probe_us"], x["mean_us"]) > 0, "步时无效")
        require(x["mean_us"] <= x["slow_rank_us"], "跨路统计")
        require(all(x[t+"_us"] >= 0 for t in WHOLE), "分段为负")
        require(abs(sum(x[t+"_us"] for t in WHOLE) - x["mean_us"]) <= .000006, "跨度不闭合")
        require(x["plain_us"] == groups[(*k[:3], 0)]["plain_us"], "对照变化")
        if k in detail:
            r = detail[k]
            require(0 <= r["last_fraction"] <= 1 and r["last_margin_us"] >= 0, "末位统计")
            require(all(r[t+"_us"] >= 0 for t in FRONT), "分段时间")
            require(abs(sum(r[t+"_us"] for t in FRONT)-x["gate_us"]) < .000004, "门控不闭合")
            require(r["join_us"] == x["join_us"] and r["experts_us"] == x["experts_us"],
                    "非同一记录")
            require(abs(r["top6_end_us"]-r["top6_ready_us"]-r["top6_us"]) < .000002, "Top6")
            require(0 <= r["top6_us"] <= r["route_us"] and
                    r["mask0_us"] <= r["first_product_us"] <= r["w1_us"] <= r["experts_us"],
                    "任务先后")
    return groups, detail


def report(folder, build=1862):
    cols = FLAGS + "detailed plain_us probe_us mean_us slow_rank_us "
    span = table(folder, "gate-span-1893.csv", cols+" ".join(x+"_us" for x in WHOLE))
    fields = [x+"_us" for x in FRONT+INSIDE]
    fields.insert(fields.index("last_margin_us"), "last_fraction")
    path = table(folder, "gate-path-1893.csv", FLAGS+" ".join(fields))
    groups, detail = check(span, path)
    result = {}
    for length in (128, 2048):
        keys = [(build, length, s, 1) for s in (77, 79)]
        metrics = {c: round(mean(detail[k][c] for k in keys), 5) for c in fields}
        for d, label in enumerate(["sparse", "detailed"]):
            rows = [groups[(*k[:3], d)] for k in keys]
            metrics[label+"_tax_us"] = round(mean(r["probe_us"]-r["plain_us"] for r in rows), 3)
        result[length] = metrics
    return result


if __name__ == "__main__":
    print(json.dumps(report(Path(__file__).resolve().parent), indent=2, allow_nan=False))
