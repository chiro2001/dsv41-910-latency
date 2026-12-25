"""Export numerical summaries from bench_index and same-request runner traces."""
import argparse
import json
from pathlib import Path


def probes(name):
    rows = []
    for line in Path(name + ".log").read_text().splitlines():
        if line.startswith("{"):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get("kind") in {"compare", "latency_us", "prologue", "ordered"}:
                rows.append(r)
    return rows


def runs(names):
    out, base = {}, {}
    for i, name in enumerate(names):
        records = []
        for row in map(json.loads, Path(name + ".jsonl").read_text().splitlines()):
            if "inspection" in row:
                args = row["args"]
                flags = {k: v for k, v in row["env"].items() if k in ("LX_PATCH", "LX_QSLI_TABLE") or
                         k.startswith("LX_INDEX_")}
                settings = {k: args[k] for k in ("tp", "context", "warmup", "seed", "prompts", "out", "repeat")}
                continue
            s = row["summary"]
            if s["run"] < 0:
                continue
            ids = row["token_ids"]
            key = s["prompt"], s["seed"], s["tokens"]
            if i == 0:
                base[key] = ids
            if key not in base or len(ids) != len(base[key]):
                raise ValueError(f"No matching baseline for {key}")
            mismatch = [j for j, (u, v) in enumerate(zip(ids, base[key])) if u != v]
            rec = {k: s[k] for k in ("run", "prompt", "tokens", "step_ms", "peak_gib")}
            rec.update(different_ids=len(mismatch), first_difference_zero_based=mismatch[0] if mismatch else None)
            records.append(rec)
        out[name] = {"settings": settings, "flags": flags, "records": records}
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--probe", default="idx_probe")
    p.add_argument("--scale", default=None)
    p.add_argument("--runs", nargs="*", default=[])
    args = p.parse_args()
    result = {"probes": probes(args.probe), "runs": runs(args.runs)}
    if args.scale:
        result["scale"] = probes(args.scale)
        result["scale_tests"] = [line for line in Path(args.scale + ".log").read_text().splitlines()
                                 if line.startswith("PASS scale graph ")]
    print(json.dumps(result, indent=2))
