"""Recreate the redacted experiment summary from the private benchmark logs."""
import hashlib
import json
from pathlib import Path


def rows(path):
    with open(path, encoding="utf8") as f:
        return [json.loads(s) for s in f if s.startswith("{")]


def profile(path):
    raw = rows(path)
    header = raw[0]
    warmup = next(r["summary"] for r in raw if r.get("summary", {}).get("run") == -1)
    run = next(r for r in raw if r.get("summary", {}).get("run") == 0)
    data = run["summary"]
    assert all(x["finite"] == x["total"] for x in warmup["checks"].values())
    return (
        {k: v for k, v in header["args"].items() if k != "trace"},
        {k: data[k] for k in ("step_ms", "e2e_tps", "normalized_tps", "peak_gib", "stats")},
        run["token_ids"],
    )


def graph(path):
    data = {}
    count = 0
    done = False
    for row in Path(path).read_text().splitlines():
        if row.startswith("T "):
            active = data[row.split()[1]] = {}
        if row.startswith("{"):
            entry = json.loads(row)
            if "test" in entry:
                assert entry["ok"], entry
                count += 1
            if "bench" in entry:
                active[entry["bench"]] = entry["median_us"]
        if row == "completed":
            done = True
    assert done and count == 56, count
    return {"checks_passed": count, "median_us": data}


def main():
    config, base, base_ids = profile("same_native.jsonl")
    patch_config, patched, patched_ids = profile("same_mixed.jsonl")
    assert config == patch_config
    assert len(base_ids) == len(patched_ids) == 256
    assert base["stats"] == patched["stats"]
    matched = [x == y for x, y in zip(base_ids, patched_ids)]
    paired = {
        "config": config,
        "native": base,
        "mixed": patched,
        "mean_ms_saved": base["step_ms"]["mean"] - patched["step_ms"]["mean"],
        "mean_pct_saved": 100 * (1 - patched["step_ms"]["mean"] / base["step_ms"]["mean"]),
        "common_prefix_tokens": next((i for i, same in enumerate(matched) if not same), len(matched)),
        "same_token_count": sum(matched),
    }
    acc = rows("exact_accuracy.log")
    changes = [r for r in acc if r.get("kind") == "graph_changed_input"]
    assert len(changes) == 10
    worst = [r for r in acc if r.get("kind") == "worst"]
    assert [(r["tokens"], r["steps"]) for r in worst] == [(6, 80), (5, 6)]
    files = sorted(Path("build").glob("*.so")) + sorted(Path("csrc").glob("*"))
    print(json.dumps({
        "device": "Ascend910_9382",
        "scope": "dummy weights, 16 routed experts, synthetic acceptance, TP1, V2 FULL_DECODE_ONLY",
        "engine": paired,
        "micro": graph("final_graph.log"),
        "changed_input_cases": len(changes),
        "worst": worst,
        "sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
    }, indent=2))


if __name__ == "__main__":
    main()
