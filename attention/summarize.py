"""Distill local experiment logs into shareable timing and numerical summaries.

Run from the attention/ directory on the machine where the logs were written.
No prompts, token IDs, paths, environment dumps or process IDs are exported.
"""
from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path


def stack(name):
    rows = []
    result = {}
    for line in Path(name + ".log").read_text().splitlines():
        if line.startswith("Namespace("):
            call = ast.parse(line, mode="eval").body
            result["args"] = {arg.arg: ast.literal_eval(arg.value) for arg in call.keywords}
        elif line.startswith("Attention oracle passed"):
            result["oracle_max_relative_l2"] = float(line.split()[-1])
        elif line.startswith("vllm_component_delta "):
            rows.append(ast.literal_eval(line.split(" ", 3)[-1]))
        elif line.startswith("{"):
            try:
                row = json.loads(line)
            except ValueError:
                continue
            kind = row.get("kind")
            if kind == "graph_validation":
                result["graph_dynamic_errors"] = row["dynamic"]
            if kind == "qli_exact":
                result.setdefault("qli_exact", []).append(row["start"])
            if kind == "latency_us" and row["name"] in ("target_40", "draft_ctx_and_3"):
                result[row["name"] + "_us"] = {k: row[k] for k in ("low", "median", "high")}
            if kind == "layout":
                result.setdefault("layout", {})[row["name"]] = {k: row[k] for k in ("us", "err")}
        elif line == "PASS":
            result["passed"] = True
    if rows:
        result["vllm_comparisons"] = len(rows)
        keys = set().union(*(row.keys() for row in rows))
        result["vllm_max_relative_l2"] = {k: max(r.get(k, 0) for r in rows) for k in keys}
    return result


def projection(name):
    out = []
    settings = {}
    for line in Path(name + ".log").read_text().splitlines():
        if not line.startswith("{"):
            continue
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if r.get("kind") == "settings":
            settings = {k: r[k] for k in ("a", "b", "pairs", "rows", "tp", "weights", "draws", "depth", "aic", "aiv") if k in r}
        if "stage" not in r:
            continue
        if r["status"] == "failed":
            r.pop("error", None)
        out.append(r)
    return {"settings": settings, "records": out}


def engine(names):
    base = base_run = None
    out = {}
    for name in names:
        rows = []
        for r in map(json.loads, Path(name + ".jsonl").read_text().splitlines()):
            if "token_ids" not in r or r["summary"]["run"] < 0:
                continue
            s = r["summary"]
            ids = r["token_ids"]
            identity = (s["seed"], s["prompt"], s["tokens"])
            if base is None:
                base = ids
                base_run = identity
            if identity != base_run:
                raise ValueError("Mismatched seed, prompt length or output length")
            diff = [i for i, (a, b) in enumerate(zip(base, ids)) if a != b]
            if len(ids) != len(base):
                diff.extend(range(min(len(ids), len(base)), max(len(ids), len(base))))
            row = {k: s[k] for k in ("run", "seed", "prompt", "tokens", "step_ms", "peak_gib")}
            for k in ("ttft_ms", "decode_s", "decode_tps"):
                if k in s:
                    row[k] = s[k]
            row.update(different_ids=len(diff), first_difference_zero_based=diff[0] if diff else None)
            rows.append(row)
        out[name] = rows
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stack", nargs="*", default=[])
    p.add_argument("--projection", nargs="*", default=[])
    p.add_argument("--engine", nargs="*", default=[], help="Same seed and request, baseline first")
    args = p.parse_args()
    result = {}
    if args.stack:
        result["single_die_stack"] = {n: stack(n) for n in args.stack}
    if args.projection:
        result["single_die_projections"] = {n: projection(n) for n in args.projection}
    if args.engine:
        result["engine"] = engine(args.engine)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
