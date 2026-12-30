"""Inspect per-core pipeline markers without combining clock epochs or device IDs."""
import argparse
import json
from pathlib import Path
from statistics import median


def span(rows, lo, hi):
    return [row[hi] - row[lo] for row in rows if row[hi] is not None and row[lo] is not None]


def analyze(item):
    if len(item) not in (60, 72) or any(len(row) != 8 for row in item):
        raise ValueError("Expected 20/40 or 24/48 Cube/Vector records of eight marks")
    aic = item[:20]
    grid = len(item) // 3
    aiv = item[grid:]
    c = item[:18 if grid == 20 else 24]
    # Scalar spans only. In-flight DMA and the tail of a Cube operation may
    # cross these marks. Wait windows include any concurrent device work.
    return {
        "w1_issue_first": median(span(c, 1, 2)),
        "w1_issue_rest": median(span(c, 2, 3)),
        "first_vector_window": max(span(aiv, 2, 3)),
        "w2_first_window": median(span(aic, 4, 5)) if aic[0][4] is not None else None,
        "w2_wait_tail": median(span(aic, 5, 6)) if aic[0][5] is not None else None,
        "w2_tail_window": median(span(aic, 6, 7)),
        "v_last_window": max(span(aiv, 5, 6)),
    }


def report(path):
    data = json.loads(path.read_text())
    for n, modes in data["ticks"].items():
        samples = data["timings"][n]
        baseline = samples[0]
        print(f"seed {data['seed']} / experts {n} / separate {median(baseline):.3f} us")
        for key, frames in modes.items():
            times = samples[int(key)]
            agg = [analyze(f) for f in frames]
            metrics = {k: median(x[k] for x in agg) for k, v in agg[0].items() if v is not None}
            wins = sum(x < y for x, y in zip(times, baseline, strict=True))
            print(f"mode {key} {median(times):.3f} us, wins {wins}/{len(times)}, ticks {metrics}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("inputs", nargs="+", type=Path)
    for src in cli.parse_args().inputs:
        report(src)
