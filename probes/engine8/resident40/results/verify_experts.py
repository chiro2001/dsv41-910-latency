"""核对辅助权重、预填充和整机转换数据之间的对应关系。"""
from collections import defaultdict
import csv
from pathlib import Path
from math import isfinite

from verify import require, table

W1 = 144 * 1152 * 5120 // 2
SLOT = 640 * 2304 // 2
W2 = 384 * SLOT
FRAMES = {(n, s) for n in (128, 2048) for s in (77, 78, 79, 80)}


def grouped(rows, fields):
    out = {}
    for row in rows:
        key = tuple(row[f] for f in fields)
        require(key not in out, key)
        out[key] = row
    return out


def helper(folder):
    shape = "run pack experts chunks bytes_per_layer workspace_bytes allocation_delta_bytes"
    data = table(folder, "helper-1660.csv", shape)
    require(sorted(x["pack"] for x in data) == [1, 2, 4], "分块覆盖")
    for x in data:
        require(x["run"] == 1660 and x["experts"] == 144 and x["chunks"] == 3, x)
        require(x["bytes_per_layer"] == W1 and x["workspace_bytes"] == W2, x)
        require(x["allocation_delta_bytes"] >= W1 + W2, x)
    layout = table(folder, "expert-layouts.csv",
                   "run build w1_helper w2_tile ranks banks extra_w1_bytes_per_rank "
                   "extra_w2_bytes_per_rank min_free_after_bytes")
    grouped(layout, ("run", "build"))
    for r in layout:
        require(r["w1_helper"] in (0, 1) and r["w2_tile"] in (0, 1), r)
        require(r["ranks"] == r["banks"] == 8 and r["min_free_after_bytes"] >= 2**32, r)
        require(r["extra_w1_bytes_per_rank"] == 8 * W1 and r["extra_w2_bytes_per_rank"] == 8 * W2, r)
    return len(layout)


def prefill(folder):
    shape = ("run method rows active bf16_values device_mean_us device_median_us device_max_us "
             "host_mean_us host_median_us host_max_us peak_allocated_bytes")
    methods = ("current", "fused", "split32", "split16")
    cases = {(6, 6), (768, 128), (768, 334), (12288, 384)}
    with (folder / "prefill-1661.csv").open(encoding="utf-8", newline="") as stream:
        data = csv.DictReader(stream)
        require(data.fieldnames == shape.split(), shape)
        seen = set()
        for row in data:
            require(None not in row and None not in row.values(), "数据缺列")
            key = row.pop("method"), int(row["rows"]), int(row["active"])
            require(key not in seen, key)
            seen.add(key)
            v = {k: float(x) for k, x in row.items()}
            require(all(isfinite(x) and x > 0 for x in v.values()), key)
            require(v["run"] == 1661 and v["bf16_values"] == 640 * key[1], key)
            for clock in ("host", "device"):
                require(max(v[clock + "_" + k + "_us"] for k in ("mean", "median")) <=
                        v[clock + "_max_us"], key)
    require(seen == {(m, n, a) for m in methods for n, a in cases}, "单路还原覆盖")
    return len(seen)


def conversion(folder):
    draft = table(folder, "draft-checks.csv",
                  "run reference resident ranks records matched_outputs full prefill kv_only t5 fused_per_rank lanes")
    draft = grouped(draft, ("run",))
    checks = table(folder, "tile-checks.csv",
                   "run build reference ranks w2_pairs layer_restores active_experts written_experts "
                   "w2_restore_payload_bytes_per_rank w2_conversion_peak_bytes w2_conversion_s "
                   "w1_prefix_pairs w1_conversion_peak_bytes w1_conversion_s")
    by_run = grouped(checks, ("run",))
    seen = {}
    for row in checks:
        key = row["run"],
        require(key in draft, key)
        d = draft[key]
        require(d["matched_outputs"] == 37 and d["ranks"] == row["ranks"] == 8, key)
        require(row["reference"] == d["reference"] and row["build"] == d["resident"], key)
        require(row["layer_restores"] == 40 * d["prefill"] == 1920, key)
        require(row["active_experts"] == row["written_experts"] == 472194, key)
        require(row["w2_restore_payload_bytes_per_rank"] == 2 * SLOT * row["active_experts"], key)
        require(row["w2_pairs"] == 8 * 40 and row["w2_conversion_s"] > 0, key)
        require(2 * 286064640 + W2 + 1536 <= row["w2_conversion_peak_bytes"] < 910 * 2**20, key)
        if row["w1_prefix_pairs"]:
            require(row["w1_prefix_pairs"] == 8 * 40 * 3 and row["w1_conversion_s"] > 0, key)
            require(W2 <= row["w1_conversion_peak_bytes"] < 910 * 2**20, key)
        else:
            require(row["w1_conversion_peak_bytes"] == row["w1_conversion_s"] == 0, key)
        if row["reference"]:
            seen[row["build"]] = row
        else:
            ref = seen.get(row["build"])
            require(ref and ref["w1_prefix_pairs"] == row["w1_prefix_pairs"], key)
    return by_run


def verify(folder):
    layouts = helper(folder)
    cases = prefill(folder)
    checks = conversion(folder)
    base = table(folder, "restore-1649.csv",
                 "run length seed layers active_experts min_active max_active measured_check_ttft_ms "
                 "est_current_ms est_fused_ms est_split32_ms est_split16_ms")
    base = grouped(base, ("length", "seed"))
    require(set(base) == FRAMES, "缺少预填充对照")
    for k, row in base.items():
        require(row["run"] == 1649 and row["layers"] == 40, k)
        require(0 < row["min_active"] <= row["active_experts"] / 40 <= row["max_active"] <= 384, k)
    full = grouped(table(folder, "requests.csv", "run length seed intervals mean_ms p95_ms drafts "
                         "accepted_draft_tokens ttft_ms"), ("run", "length", "seed"))
    rows = table(folder, "prefill-engine.csv",
                 "run build reference length seed ttft_ms layers active zero_groups read_bytes "
                 "valid_write_bytes zero_write_bytes total_write_bytes physical_bytes")
    grouped(rows, ("run", "length", "seed"))
    done = defaultdict(set)
    for r in rows:
        n = r["run"]
        frame = r["length"], r["seed"]
        require(frame in base and (n,) in checks, (n, frame))
        done[n].add(frame)
        c = checks[n,]
        require(r["build"] == c["build"] and r["reference"] == c["reference"], n)
        require(r["active"] == base[frame]["active_experts"] and r["layers"] == 40, frame)
        require(r["active"] + r["zero_groups"] == 384 * 40, frame)
        require(r["read_bytes"] == r["valid_write_bytes"] == r["active"] * SLOT, frame)
        require(r["zero_write_bytes"] == r["zero_groups"] * SLOT, frame)
        require(r["valid_write_bytes"] + r["zero_write_bytes"] == r["total_write_bytes"] == 40 * W2, frame)
        require(r["physical_bytes"] == r["total_write_bytes"] + r["read_bytes"] and r["ttft_ms"] > 0, frame)
        if not r["reference"]:
            key = (n,) + frame
            require(key in full and abs(r["ttft_ms"] - full[key]["ttft_ms"]) < .000002, key)
    require(set(done) == {n for (n,), v in checks.items() if v["w1_prefix_pairs"]}, "双预排缺少首词记录")
    require(all(frames == FRAMES for frames in done.values()), "请求不全")
    return layouts, cases, len(checks), len(rows)


if __name__ == "__main__":
    print("布局、单路还原、整机转换和首词记录数", verify(Path(__file__).resolve().parent))
