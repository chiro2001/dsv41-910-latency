"""Validate per-call snapshots of the local EP computation on eight devices."""
import csv
from collections import defaultdict
from memory import ROOT
from expert_tiles import DIMS, WIDTH


def rows():
    with (ROOT / 'expert_replay.csv').open(newline='') as f:
        for r in csv.DictReader(f):
            yield {k: int(v) for k, v in r.items()}


def validate(r):
    e = r['local_experts']
    b = r['sessions']
    if e not in DIMS or b not in (1, 2, 4, 8):
        raise ValueError('invalid expert shape')
    t, k = DIMS[e]
    layers = 40 if e == 48 else 3
    if (r['ranks'] != 8 or r['layers'] != layers or r['input'] < 128
            or r['cached'] not in (0, r['input'] - 128) or r['output'] < 1):
        raise ValueError('unexpected capture or cache state')
    elements = 8 * layers * b * t * WIDTH
    if (r['elements'] != elements or not
            0 <= r['value_differences'] <= r['bit_differences'] <= elements):
        raise ValueError('inconsistent output comparison')
    routes = layers * b * t * k
    lo, hi = r['load_min'], r['load_max']
    idle = r['idle_groups']
    live = layers * 8 - idle
    if (r['route_rows'] != routes or not 0 <= lo <= hi <= b * t * k
            or not 0 <= idle <= layers * 7 or (lo == 0) != (idle > 0)
            or not max(1, lo) * live <= routes <= hi * live
            or not live <= r['active_experts'] <= min(routes, live * e)):
        raise ValueError('inconsistent expert loads')


def report(data):
    totals = defaultdict(lambda: [0] * 5)
    seen = set()
    for r in data:
        validate(r)
        key = r['run'], r['case'], r['local_experts']
        if key in seen:
            raise ValueError('duplicate snapshot')
        seen.add(key)
        total = totals[r['run'], r['local_experts']]
        total[0] += 1
        for i, field in enumerate(('route_rows', 'elements', 'bit_differences', 'value_differences'), 1):
            total[i] += r[field]
    if not totals:
        raise ValueError('empty replay')
    return [(*k, *v) for k, v in sorted(totals.items())]


if __name__ == '__main__':
    print('run local_experts frames routes elements bitwise_different_elements different_values')
    for row in report(rows()):
        print(*row)
