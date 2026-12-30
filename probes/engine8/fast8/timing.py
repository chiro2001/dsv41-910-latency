"""Recompute relative durations using only local differences and the request mean."""
import csv
from pathlib import Path


def main():
    fields = 'work_mean work_max wait_mean wait_min total_mean total_min'.split()
    with Path(__file__).with_suffix('.csv').open() as f:
        rows = list(csv.DictReader(f))
    print('length section n step_ms local_ms spread_ms collective_ms extra_wait_ms')
    for length, n in [('128', 33), ('2048', 34)]:
        keys = None
        for section in ('even', 'odd', 'draft'):
            part = [r for r in rows if r['length'] == length and r['section'] == section]
            current = {(r['seed'], r['sample'], r['cycle_ticks'], r['request_mean_ms']) for r in part}
            if keys is None:
                keys = current
            if current != keys or len(part) != len(keys) or len(keys) != n:
                raise ValueError('Incomplete step coverage')
            sums = [0.] * len(fields)
            for r in part:
                v = [float(r[field]) for field in fields]
                if not (0 <= v[0] <= v[1] and 0 <= v[3] <= v[2] <= v[4] and v[3] <= v[5] <= v[4]):
                    raise ValueError('Invalid duration')
                sums = [total + value for total, value in zip(sums, v)]
            elapsed = sum(float(r['request_mean_ms']) for r in part)
            ticks = sum(float(r['cycle_ticks']) for r in part)
            work, maximum, wait, earliest, total, _ = [x * elapsed / ticks / n for x in sums]
            print(length, section, n, *(f'{x:.4f}' for x in (
                elapsed / n, work, maximum - work, total, wait - earliest)))


if __name__ == '__main__':
    main()
