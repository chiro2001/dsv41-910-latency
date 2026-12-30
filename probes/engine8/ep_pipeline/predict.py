"""Predict routed spans only. Freeze a seed split and validate on held-out requests."""
import argparse
import json
from pathlib import Path

import numpy as np

from route_report import decode, measure


def requests(path, seed):
    groups = {}
    for line in (path/'requests.jsonl').read_text().splitlines():
        r = json.loads(line)
        if r['seed'] != seed:
            continue
        details = sorted(r['details'], key=lambda d: d['rank'])
        if [d['rank'] for d in details] != list(range(8)) or len({tuple(d['hooks']['clock73'][:2]) for d in details}) != 1:
            raise ValueError("Rank or epoch mismatch")
        key = r['prompt']
        if key in groups:
            raise ValueError("Duplicate length for seed")
        n, elapsed = measure(np.stack([decode(path, d) for d in details]))
        groups[key] = (n, elapsed['total'])
    if set(groups) != {128, 2048}:
        raise ValueError("Need short and long requests")
    return groups


def predict(train, test):
    dataset = requests(train, 77)
    fit = np.polyfit(*[np.concatenate([dataset[k][i].ravel() for k in (128, 2048)]) for i in (0, 1)], 1)
    for prompt, (n, elapsed) in requests(test, 78).items():
        observed = elapsed.max(0).sum(0)
        model = np.polyval(fit, n.max(0)).sum(0)
        delta = abs(observed-model)
        yield dict(prompt=prompt, steps=len(model), slope=fit[0], intercept=fit[1], unit="ticks",
                   mean_observed=observed.mean(), mean_predicted=model.mean(),
                   wape=delta.sum()/observed.sum(), worst_relative=(delta/observed).max())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("calibration", type=Path)
    p.add_argument("holdout", type=Path)
    args = p.parse_args()
    for result in predict(args.calibration, args.holdout):
        print(json.dumps(result, allow_nan=False))
