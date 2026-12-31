"""从脱敏分组统计复算整步均值、归一吞吐和快测对照，使用 Python 标准库。"""
from collections import defaultdict
import csv
from math import isfinite
from pathlib import Path
import sys

def require(ok, context):
    if not ok:
        raise ValueError(context)

def table(folder, name, fields, modes=()):
    with (folder / name).open(encoding="utf-8", newline="") as stream:
        data = csv.DictReader(stream)
        require(data.fieldnames == fields.split(), name)
        rows = []
        for i, line in enumerate(data, 2):
            require(None not in line and None not in line.values(), (name, i))
            for k, v in line.items():
                if k == "predecessor":
                    require(v in modes, (name, i, v))
                else:
                    x = int(v) if k in ("run", "build", "length", "seed", "intervals", "samples",
                                      "drafts", "accepted_draft_tokens") else float(v)
                    require(isfinite(x), (name, i, k))
                    line[k] = x
            rows.append(line)
    require(rows, name)
    return rows

def check_full(folder):
    data = table(folder, "requests.csv",
                 "run length seed intervals mean_ms p95_ms drafts accepted_draft_tokens ttft_ms")
    results = table(folder, "decode.csv",
                   "run build length intervals mean_ms p95_ms accepted_length norm_tps ttft_ms event_t6_ms event_t5_ms")
    groups = defaultdict(list)
    for x in data:
        groups[x["run"], x["length"]].append(x)
    seen = set()
    totals = {}
    for a in results:
        key = a["run"], a["length"]
        require(key not in seen and key in groups and key[1] in (128, 2048), key)
        seen.add(key)
        xs = groups[key]
        require(sorted(x["seed"] for x in xs) == [77, 78, 79, 80], key)
        for x in xs:
            require(x["intervals"] > 0 and x["mean_ms"] > 0 and x["p95_ms"] > 0 and
                    x["drafts"] > 0 and 0 <= x["accepted_draft_tokens"] <= 5*x["drafts"], key)
            tag = x["length"], x["seed"]
            counts = x["intervals"], x["drafts"], x["accepted_draft_tokens"]
            require(totals.setdefault(tag, counts) == counts, (key, tag))
        count = sum(x["intervals"] for x in xs)
        mean = sum(x["mean_ms"] * x["intervals"] for x in xs) / count
        acc = 1 + sum(x["accepted_draft_tokens"] for x in xs) / sum(x["drafts"] for x in xs)
        require(count == a["intervals"] and abs(mean - a["mean_ms"]) < 0.000006, key)
        require(abs(4661 / mean - a["norm_tps"]) < 0.0051 and abs(acc - a["accepted_length"]) < 0.000051, key)
        require(abs(sum(x["ttft_ms"] for x in xs)/len(xs) - a["ttft_ms"]) < 0.000002, key)
    require(seen == set(groups) == {(n, l) for n, _ in seen for l in (128, 2048)}, "请求组不全")
    return len(data)

def check_quick(folder):
    groups = defaultdict(dict)
    for path in sorted(folder.glob("quick-*.csv")):
        rows = table(folder, path.name,
                     "run build length seed predecessor samples mean_us p95_us saved_vs_1030_us",
                     ("mixed", "steady"))
        for r in rows:
            k = r["run"], r["length"], r["seed"], r["predecessor"]
            b = r["build"]
            require(b not in groups[k] and r["mean_us"] > 0 and r["p95_us"] > 0 and r["samples"] > 0, (k, b))
            groups[k][b] = r
    require(groups, "缺少快测统计")
    arms = {}
    for k, records in groups.items():
        n, _, seed, _ = k
        require({600, 813, 1030} <= records.keys(), k)
        require(arms.setdefault(n, set(records)) == set(records), k)
        require(all((n, l, seed, mode) in groups for l in (128, 2048) for mode in ("mixed", "steady")), k)
        require(len({r["samples"] for r in records.values()}) == 1, k)
        for b, r in records.items():
            delta = records[1030]["mean_us"] - r["mean_us"]
            require(abs(delta - r["saved_vs_1030_us"]) < 0.000002, (k, b))
    return len(arms), sum(map(len, groups.values()))

if __name__ == "__main__":
    folder = Path(sys.argv[1]) if len(sys.argv) == 2 else Path(__file__).resolve().parent
    requests = check_full(folder)
    runs, rows = check_quick(folder)
    print(f"已核对 {requests} 个请求、{runs} 批快测和 {rows} 条分组统计。")
