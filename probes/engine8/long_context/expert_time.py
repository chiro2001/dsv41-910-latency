"""Summarize the slowest independent rank's local expert graph on a fixed 512K frame."""
import csv
from collections import defaultdict
from math import isfinite
from statistics import median

from expert_replay import rows as snapshots
from memory import ROOT

ORDER = (0, 1, 1, 0, 1, 0, 0, 1) * 3


def rows():
    with (ROOT / 'expert_blocks.csv').open(newline='') as f:
        for r in csv.DictReader(f):
            yield {k: float(v) if k.endswith('_ms') else int(v) for k, v in r.items()}


def aggregate(data):
    group = sorted(data, key=lambda r: r['order'])
    if ([r['order'] for r in group] != list(range(len(ORDER)))
            or tuple(r['tiles'] for r in group) != ORDER):
        raise ValueError('missing or out-of-order blocks')
    if any(r['ranks'] != 8 or r['repeats'] != 4 or not
           0 < r['min_ms'] <= r['median_ms'] <= r['max_ms'] or not isfinite(r['max_ms'])
           for r in group):
        raise ValueError('inconsistent per-block measurements')
    native, tiled = (median(r['max_ms'] for r in group if r['tiles'] == i) for i in (0, 1))
    return round(native, 6), round(tiled, 6), round(native / tiled, 4), round(native - tiled, 6)


def report():
    eligible = {(r['run'], r['local_experts'], r['sessions']) for r in snapshots()
                if r['input'] == 524288 and r['cached'] == 524160 and r['bit_differences'] == 0}
    by_shape = defaultdict(list)
    for r in rows():
        key = r['run'], r['local_experts'], r['sessions']
        if key not in eligible:
            raise ValueError('no matching bitwise validation')
        by_shape[key].append(r)
    if not by_shape:
        raise ValueError('no measured shapes')
    yield ('run', 'local_experts', 'sessions', 'native_ms', 'tiled_ms',
           'native_over_tiled', 'saving_ms')
    for key in sorted(by_shape, key=lambda t: (t[0], -t[1], t[2])):
        yield (*key, *aggregate(by_shape[key]))


if __name__ == '__main__':
    import sys
    csv.writer(sys.stdout, lineterminator='\n').writerows(report())
