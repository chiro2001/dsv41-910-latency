"""Verify recorded graph timing medians and aggregate per-rank measurements."""
from pathlib import Path
from collections import defaultdict
import statistics
import json

here = Path(__file__).resolve().parent
for name in ("fused", "tuned", "stress"):
    data = defaultdict(dict)
    for r in map(json.loads, (here / (name + ".jsonl")).read_text().splitlines()):
        assert statistics.median(r["us"]) == r["p50"]
        assert sorted(r["us"])[int(.9 * len(r["us"]))] == r["p90"]
        if r["method"] != "cube_probe":
            assert r["checked"] == 4 * r["layers"] * r["rows"] * 5120
            if name != "stress" or r["method"] != "cann_v2":
                assert r["diff"] == 0 and r["max_abs"] == 0
        key = r["e"], r["rows"], r["hits"]
        assert r["method"] not in data[key]
        data[key][r["method"]] = r
    assert len(data) == (2 if name == "stress" else 7)
    print(name)
    print("E rows hits | vLLM CANN-v2 CANN-tuned ours cube-only | saving(%) vs faster CANN, wins, diff(CANN-v2)")
    for key, methods in data.items():
        order = ("vllm", "cann_v2", "cann_tuned", "256,512", "cube_probe")
        def median(m):
            return methods[m]["p50"]
        tested = [m for m in ("cann_v2", "cann_tuned") if m in methods]
        assert ("cann_tuned" in methods) == (name == "tuned")
        saving = 100*(1-median("256,512")/min(map(median, tested)))
        ours = methods["256,512"]["us"]
        wins = sum(v < min(methods[m]["us"][i] for m in tested) for i, v in enumerate(ours))
        print(*key, "|", *(median(m) if m in methods else "-" for m in order), "|",
              round(saving,2) if name != "stress" else "-", wins, methods["cann_v2"]["diff"])
