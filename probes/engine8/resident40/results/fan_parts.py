"""Check paired 40-layer WoB intervals. Each sensitivity changes one interval in isolation."""
import csv
from math import isfinite
from pathlib import Path
from statistics import mean

PARTS = ("source payload_issue payload_fence marker_issue first_ready receive "
         "last_issue drain reduce write_issue write_drain").split()
KEYS = "run probe build length seed".split()
WINDOWS = "plain previous probe front entry exchange post".split()
FIELDS = KEYS + [s + "_us" for s in WINDOWS + PARTS + ["half_" + k for k in PARTS]]
PARENTS = (1642, 1686, 1810, 1862)


def read(folder):
    with (folder / "fan-parts-1930.csv").open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != FIELDS:
            raise ValueError("columns")
        rows = [{k: float(x) for k, x in r.items()} for r in reader]
    expected = {(1930, 1926 + i, n, length, seed)
                for i, n in enumerate(PARENTS) for length in (128, 2048) for seed in (77, 79)}
    for r in rows:
        expected.remove(tuple(r[k] for k in KEYS))
        if not all(isfinite(x) and x >= 0 for x in r.values()):
            raise ValueError("range")
        if min(r[x + "_us"] for x in WINDOWS) <= 0:
            raise ValueError("missing interval")
        if abs(sum(r[x + "_us"] for x in PARTS) - r["exchange_us"]) > 0.000007:
            raise ValueError("exchange")
        if abs(sum(r[x + "_us"] for x in ("entry", "exchange", "post")) - r["front_us"]) > 0.000003:
            raise ValueError("arrival")
        for x in PARTS:
            if r["half_" + x + "_us"] > r[x + "_us"] / 2 + 0.000001:
                raise ValueError(x)
    if expected:
        raise ValueError("coverage")
    return rows


def report(folder):
    rows = read(folder)
    for length in (128, 2048):
        sample = [r for r in rows if r["length"] == length and r["build"] == 1862]
        print(length, "us", "two seeds")
        for name in PARTS:
            duration = mean(r[name + "_us"] for r in sample)
            gain = mean(r["half_" + name + "_us"] for r in sample)
            print(f"{name:16} {duration:8.3f} {gain:8.3f}")


if __name__ == "__main__":
    report(Path(__file__).resolve().parent)
