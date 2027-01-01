"""Validate per-batch simultaneous output windows in the synchronized queue tests."""
from collections import defaultdict
import csv
import math
from memory import ROOT


def rows():
    with (ROOT / 'emission.csv').open(newline='') as f:
        for r in csv.DictReader(f):
            yield {k: None if v == '' else float(v) if '.' in v else int(v)
                   for k, v in r.items()}


def validate(r):
    n = r['sessions']
    all_active = r['all_active']
    count = r['stable_intervals']
    if (n not in (1, 2, 4, 8) or not 0 <= all_active <= r['deliveries']
            or not 0 <= count <= max(0, all_active - 1)
            or not count * n <= r['stable_tokens'] <= min(count * 6 * n, r['output'] * n)
            or any(r[k] < 0 for k in ('pause_ms', 'enqueue_ms', 'resume_ms'))):
        raise ValueError('inconsistent output batches')
    if not count:
        if r['stable_ms'] or r['interval_p95_ms'] is not None or r['stable_tps'] is not None:
            raise ValueError('no simultaneous output interval')
    elif (not 0 < r['interval_p95_ms'] <= r['stable_ms']
          or not math.isclose(r['stable_tps'], 1000 * r['stable_tokens'] / r['stable_ms'],
                              abs_tol=.0001)):
        raise ValueError('invalid steady interval summary')


def report():
    groups = defaultdict(list)
    for r in rows():
        validate(r)
        if r['case'] not in (0, 1, 10, 19):
            groups[r['run'], r['input'], r['sessions']].append(r)
    for key in sorted(groups):
        pair = groups[key]
        if len(pair) != 2 or pair[0]['case'] == pair[1]['case']:
            raise ValueError('expected two warm measurements')
        t = sum(x['stable_ms'] for x in pair)
        tokens = sum(x['stable_tokens'] for x in pair)
        yield (*key, tokens, round(t, 3), round(tokens * 1000 / t, 2) if t else None)


if __name__ == '__main__':
    print('run input sessions warm_tokens simultaneous_ms observed_tps')
    for line in report():
        print(*line)
