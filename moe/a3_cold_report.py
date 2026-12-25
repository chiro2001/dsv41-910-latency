"""Summarize paired graph replays with the same changing gate inputs."""
import argparse
import json
import statistics
from pathlib import Path


def rows(path):
    for line in path.read_text().splitlines():
        if not line.startswith("{"):
            continue
        r = json.loads(line)
        if "times_us" in r:
            assert not r["diff"] and r["checked"] > 0
            assert len(r["hits_by_step"]) == len(r["times_us"])
            assert abs(r["median_us"]-statistics.median(r["times_us"])) < .001
            yield r


def report(path):
    data = list(rows(path))
    if not data:
        raise ValueError(f"No completed runs in {path}")
    print(path)
    print("pattern  bank layer   E  T  hits reuse   op   config                p50_us   p90_us   GB/s   paired_us")
    base = {}
    def key(r):
        return tuple(r[z] for z in ("pattern","banks","layers","seed","e","tokens","mode","restrict"))
    for r in data:
        if key(r) not in base or r["spec"] == "candidate":
            base[key(r)] = r
    for r in data:
        ref = base[key(r)]
        assert ref["hits_by_step"] == r["hits_by_step"]
        dif = [a-b for a,b in zip(r["times_us"],ref["times_us"])]
        print("{pattern:8} {banks:4} {layers:4} {e:4} {tokens:2} {hits:5.2f} {same_bank_overlap:5.2f} "
              "{mode:>4}  {spec:<20} {median_us:7.2f} {p90_us:8.2f} {weight_GBs:6.1f}"
              .format(**r), f"{statistics.median(dif):10.2f}")
    print("Checked elements",sum(r["checked"] for r in data),"mismatches",sum(r["diff"] for r in data))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", type=Path, nargs="+")
    for path in parser.parse_args().paths:
        report(path)
