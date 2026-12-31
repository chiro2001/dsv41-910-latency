"""校验整步长尾汇总、两级逐位核对和定向汇集次数。"""
from pathlib import Path
from verify import require, table


def verify(folder):
    checks = table(folder, "checks.csv",
                   "run build rank_records epochs local_elements gathered_elements paired_requests "
                   "matched_rows draft_graphs_per_rank checked_tokens_per_rank cache_elements_per_rank "
                   "embedding_elements_per_rank")
    refs = {}
    for c in checks:
        n = c["run"]
        require(n not in refs and all(x > 0 and x == int(x) for x in c.values()), n)
        require(c["gathered_elements"] == 8*c["local_elements"], n)
        require(c["rank_records"] == 104 and c["paired_requests"] == 37 and c["matched_rows"] == 4328, n)
        refs[n] = c

    decoded = table(folder, "decode.csv",
                    "run build length intervals mean_ms p95_ms accepted_length norm_tps ttft_ms event_t6_ms event_t5_ms")
    full = {(r["run"], r["length"]): r for r in decoded}
    tails = table(folder, "latency-tails.csv",
                  "run length intervals p50_ms p90_ms p95_ms p99_ms max_ms above_8ms")
    seen = set()
    for t in tails:
        key = t["run"], t["length"]
        require(key in full and key not in seen, key)
        r = full[key]
        require(t["intervals"] == r["intervals"] and t["p95_ms"] == r["p95_ms"], key)
        quantiles = [t[f"p{p}_ms"] for p in (50, 90, 95, 99)] + [t["max_ms"]]
        require(quantiles == sorted(quantiles) and quantiles[0] > 0 and t["max_ms"] >= r["mean_ms"], key)
        count = t["above_8ms"]
        n = r["intervals"]
        require(count == int(count) and 0 <= count <= n, key)
        for p, value in zip((50, 90, 95, 99, 100), quantiles):
            require((value > 8) == ((p*n+99)//100 > n-count), (key, p))
        seen.add(key)
    require(seen == full.keys(), "有请求缺失分位数")

    draft = table(folder, "draft-checks.csv",
                  "run reference resident ranks records matched_outputs full prefill kv_only t5 fused_per_rank lanes")
    builds = set()
    ids = set()
    for d in draft:
        n = d["run"]
        require(n not in ids and d["reference"] in (0, 1), n)
        ids.add(n)
        require(d["ranks"] == 8 and d["lanes"] == 30 and d["records"] == 13, n)
        require(d["matched_outputs"] == 37 and d["kv_only"] == 12, n)
        require(d["t5"] == d["full"] + d["prefill"] == 2368 and d["fused_per_rank"] == 5*d["t5"], n)
        if d["reference"]:
            require(n in refs and d["resident"] == refs[n]["build"], n)
            require(refs[n]["draft_graphs_per_rank"] == d["t5"], n)
            builds.add(d["resident"])
        else:
            require(d["resident"] in builds and all(full[n, l]["build"] == d["resident"] for l in (128, 2048)), n)
    check_projection(folder, {d["run"]: d for d in draft})
    return len(refs), len(seen), len(ids)


def check_projection(folder, draft):
    rows = table(folder, "projection-checks.csv",
                 "run check_run build reference ranks columns graphs_per_rank checked_columns_per_rank "
                 "packed_bytes_per_rank kv_tokens min_free_bytes peak_reserved_bytes")
    index = {}
    for p in rows:
        n = p["run"]
        c = p["check_run"]
        require(n in draft and n not in index and all(x == int(x) and x >= 0 for x in p.values()), n)
        d = draft[n]
        require(p["reference"] == d["reference"] and p["build"] == d["resident"], n)
        require(p["ranks"] == d["ranks"] and p["columns"] == 5 and p["graphs_per_rank"] == d["t5"], n)
        require(p["checked_columns_per_rank"] == d["fused_per_rank"] * d["reference"], n)
        require(p["packed_bytes_per_rank"] == 253 * 64 * 256 * 2 and p["kv_tokens"] >= 8192, n)
        require(p["min_free_bytes"] > 0 and p["peak_reserved_bytes"] >= p["packed_bytes_per_rank"], n)
        if p["reference"]:
            require(n == c, n)
        else:
            require(c in index and index[c]["reference"] and index[c]["build"] == p["build"], (n, c))
        index[n] = p


if __name__ == "__main__":
    print("逐位校验、分位数组与定向汇集记录数", verify(Path(__file__).resolve().parent))
