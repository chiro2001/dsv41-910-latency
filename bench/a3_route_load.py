"""Relate expert counts to unprofiled A3 cadence within individual requests."""
import json
from collections import defaultdict
from statistics import mean

import numpy as np

from a3_single_die import DEFAULT, validate

COUNTS = DEFAULT.with_name('a3_route_load.jsonl')
SERIES = 'qa_packed_joined'
LAGS = (-2, -1, 0, 1, 2)


def pair_requests(timing, counts):
    validate(timing)
    samples = defaultdict(list)
    for t in timing:
        if t['series'] == SERIES:
            samples[t['length'], t['seed']].append(t['step_ns'])
    paired = defaultdict(list)
    for row in sorted(counts, key=lambda r: (r['length'], r['seed'])):
        if set(row) != {'length', 'seed', 'rank0', 'sum8', 'layer_max'}:
            raise ValueError('Unexpected route data fields')
        key = row['length'], row['seed']
        if not all(type(v) is int for v in key) or key not in samples:
            raise ValueError('Unexpected or duplicate route request')
        runs = samples.pop(key)
        n = len(runs[0])
        if len(runs) != 4 or any(len(r) != n for r in runs):
            raise ValueError('Mismatched repeated timings')
        for name in ('rank0', 'sum8', 'layer_max'):
            v = row[name]
            if not isinstance(v, list) or len(v) != n or any(type(j) is not int for j in v):
                raise ValueError('Route counts do not match the timed request')
        # Per layer 6 tokens each select 6 distinct experts. Each expert has one owner.
        for r, total, mx in zip(row['rank0'], row['sum8'], row['layer_max']):
            if not (0 <= r <= mx <= total <= 40 * 36 and 40 * 6 <= total <= 8 * mx):
                raise ValueError('Impossible aggregate route counts')
        ms = np.mean(runs, axis=0) / 1e6
        paired[key[0]].append((row, ms))
    if samples:
        raise ValueError('Missing route requests')
    return paired


def align(pairs, lag):
    """Keep a common set of predictors for all offsets, without crossing requests."""
    if lag not in LAGS:
        raise ValueError('Unsupported offset')
    x, y = [], []
    for row, ms in pairs:
        x.extend(row['rank0'][2:-2])
        y.extend(ms[2+lag:len(ms)-2+lag])
    return np.array(x), np.array(y)


def analyze(pairs):
    result = {}
    for lag in LAGS:
        x, y = align(pairs, lag)
        if not np.ptp(x) or not np.ptp(y):
            raise ValueError('Undefined correlation')
        result[lag] = float(np.corrcoef(x, y)[0, 1])
    x, y = align(pairs, 1)
    slope_us = float(np.polyfit(x, y, 1)[0]) * 1e3
    return len(x), result, slope_us


def read(path):
    with path.open() as f:
        return [json.loads(line) for line in f]


def main():
    groups = pair_requests(read(DEFAULT), read(COUNTS))
    for n, pairs in sorted(groups.items()):
        print('prompt', n, 'rank0, mean over 8, sum of per-layer maxima')
        for name in ('rank0', 'sum8', 'layer_max'):
            v = mean(x for row, _ in pairs for x in row[name])
            print(name, round(v / (8 if name == 'sum8' else 1), 3))
        print('seeds pairs', *['r%+d' % i for i in LAGS], 'us_per_expert_at_+1')
        for group in [[p] for p in pairs] + [pairs]:
            k, r, slope = analyze(group)
            print(','.join(str(p[0]['seed']) for p in group), k,
                  *(f'{r[j]:.4f}' for j in LAGS), f'{slope:.2f}')


if __name__ == '__main__':
    main()
