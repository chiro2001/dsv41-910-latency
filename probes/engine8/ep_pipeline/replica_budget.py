"""Offline bound on distinct expert reads. No communication, routing or clock model."""
import argparse
import json
from pathlib import Path
import numpy as np

from layout import calibrate, validate


def multiplicity(matrix):
    ids = validate(matrix)
    counts = np.zeros((*ids.shape[:2], 384), np.int16)
    for frame, rows in zip(ids, counts, strict=True):
        np.add.at(rows, (np.arange(40)[:, None], frame), 1)
    return counts.reshape(*ids.shape[:2], 8, 48)


def select(counts, live, order, slots, by_rank=False):
    # The donor never gives away more than half of the pair's load difference.
    quota = np.maximum(0, live-live[..., np.arange(8)^1])//2
    hits = np.take_along_axis(counts, order if order.ndim == 4 else order[None], axis=3)
    candidates = (hits > 0).cumsum(axis=3) <= quota[..., None]
    used = np.zeros_like(live)
    sent = np.zeros_like(live)
    for h, ok in zip(np.moveaxis(hits, -1, 0), np.moveaxis(candidates, -1, 0), strict=True):
        take = ok & (h > 0) & (used+h <= slots)
        sent += take
        used += h*take
    changed = live-sent+sent[..., np.arange(8)^1]
    if not np.array_equal(changed.sum(-1), live.sum(-1)) or np.any(changed.max(-1)>live.max(-1)):
        raise ValueError('Invalid reassignment')
    return changed if by_rank else changed.max(-1)


def bounds(calibration, workload):
    counts = multiplicity(workload)
    live = (counts > 0).sum(-1)
    order = calibrate(calibration)
    top = live.max(-1)
    # With unrestricted local replicas choose the experts costing fewest return rows first.
    cheapest = np.argsort(np.where(counts, counts, 7), axis=-1, kind='stable')
    unrestricted = select(counts, live, cheapest, 4)
    pairs = (live[..., ::2]+live[..., 1::2]+1)//2
    results = {'original': top}
    for cap in (2, 3, 8):
        results[f'top{cap}'] = select(counts, live, order[..., :cap], 4)
    results['all_pair_four_rows'] = unrestricted
    results['all_pair'] = pairs.max(-1)
    results['all_eight'] = (live.sum(-1)+7)//8
    chain = list(results.values())
    if any(np.any(x < y) for x, y in zip(chain, chain[1:])):
        raise ValueError('Invalid lower bounds')
    return {name: dict(mean_peak=round(float(x.mean()), 5),
                       saved_per_40=round(float((top-x).sum(1).mean()), 5))
            for name, x in results.items()}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--calibration', nargs='+', type=Path, required=True)
    p.add_argument('--workload', type=Path, required=True)
    a = p.parse_args()
    if any(f.samefile(a.workload) for f in a.calibration):
        p.error('Hold out the evaluation request')
    training = np.concatenate([np.load(f, allow_pickle=False) for f in a.calibration])
    print(json.dumps(bounds(training, np.load(a.workload, allow_pickle=False))))
