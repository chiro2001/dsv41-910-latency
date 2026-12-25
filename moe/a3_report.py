"""Verify and summarize archived A3 measurements with Python's standard library."""
import argparse
import json
from pathlib import Path
from statistics import mean, median


def read(path):
    with path.open() as f:
        return [json.loads(line) for line in f if line.startswith("{")]


def verify(root):
    q = read(root/"a3quant2.jsonl")
    assert q[-1] == {"rows": 384, "bad": 0}
    rows = read(root/"a3route2.jsonl")
    routes = [r for r in rows if "trial" in r]
    assert rows[-1]["failures"] == 0 and len(routes) == 12*121
    assert all(r["finite"] and not (r["q"] or r["scale"] or r["out"] or r["order"]) for r in routes)
    report = {"quant_peaks": q[-1]["rows"], "route_eager": sum(not r["graph"] for r in routes),
              "route_replays": sum(r["graph"] for r in routes), "sweeps": {}, "tp2_per_rank": []}
    for name in ("a3cold2", "a3tune1", "a3tune2", "a3tune3", "a3tune4b", "a3memory", "a3memory2"):
        tests = read(root/(name+".jsonl"))
        assert tests
        for row in tests:
            assert all(v["finite"] and v["diff"] == 0 for v in (row["compare"], *row["replay"]))
        report["sweeps"][name] = dict(trials=len(tests), replays=sum(len(r["replay"]) for r in tests))
    sweep = read(root/"a3tune4b.jsonl")
    for t in (6, 5):
        base = next(r for r in sweep if r["t"] == t and r["sparse"] == "0")
        gmm = next(r for r in sweep if r["t"] == t and r["tile"] == "384,1024")
        assert base["hits"] == gmm["hits"] and gmm["layers"] == 4 and gmm["i"] == 1152
        old, new = base["median_us"], gmm["median_us"]
        # Count one read of the three packed matrices per active expert. This
        # is logical volume, not a hardware measurement of external traffic.
        mb = mean(base["hits"])*5120*1152*1.5/1e6
        report["tp2_per_rank"].append(dict(t=t, e=base["e"], hits=base["hits"],
            original_us=round(old, 3), custom_us=round(new, 3),
            saving_pct=round((1-new/old)*100, 2), logical_routed_mb=round(mb, 3),
            logical_gb_s=round(mb*1000/new, 1)))
    seq, steps = [], []
    for name in ("a3worker384base", "a3worker384d"):
        checks = [json.loads(line[len("LX_A3 "):]) for line in (root/(name+".check")).read_text().splitlines()
                  if line.startswith("LX_A3 ")]
        assert sorted(row["check"][0] for row in checks if row.get("identical")) == [5, 6]
        traces = read(root/(name+".jsonl"))[1:]
        assert [len(row["token_ids"]) for row in traces] == [64, 384, 384]
        seq.append([row["token_ids"] for row in traces])
        steps.append([round(row["summary"]["step_ms"]["mean"], 4) for row in traces[1:]])
    assert seq[0] == seq[1]
    report["tp1_e384"] = dict(same_ids=[len(z) for z in seq[0]], baseline_ms=steps[0], custom_512_ms=steps[1])
    memory = read(root/"a3memory2.jsonl")
    report["schedule_reversal"] = {}
    for schedule in (0, 2):
        values = [r["median_us"] for r in memory if r["t"] == 6 and r["sparse"] == "both"
                  and r["schedule"] == schedule]
        report["schedule_reversal"][schedule] = dict(count=len(values), median_us=round(median(values), 2))
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("data", type=Path, nargs="?", default=Path(__file__).resolve().parent/"data"/"a3")
    args = ap.parse_args()
    print(json.dumps(verify(args.data), indent=2))
