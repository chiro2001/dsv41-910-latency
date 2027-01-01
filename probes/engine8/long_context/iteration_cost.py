"""Summarize real vs dummy iteration costs for the same six calls."""
import csv
from memory import ROOT


def read():
    with (ROOT / 'iteration_cost.csv').open(newline='') as f:
        rows = [{k: v if k == 'weights' else float(v) if '.' in v else int(v)
                 for k, v in row.items()} for row in csv.DictReader(f)]
    if [(r['weights'], r['case']) for r in rows] != [
            (kind, i) for kind in ('real', 'dummy') for i in range(6)]:
        raise ValueError('expected six paired calls per engine')
    for r in rows:
        if (not 0 < r['worker_min_s'] <= r['worker_max_s'] <= r['constructor_s']
                or not 0 < r['decode_s'] <= r['elapsed_s']
                or not 0 <= r['accepted'] <= r['verified'] <= 5 * r['drafts']
                or r['drafts'] <= 0):
            raise ValueError('invalid timing or counter')
    for group in (rows[:6], rows[6:]):
        if any(len({r[k] for r in group}) != 1 for k in
               ('run', 'constructor_s', 'worker_min_s', 'worker_max_s', 'pool_bytes', 'weight_gib')):
            raise ValueError('startup changed within one instance')
    for a, b in zip(rows[:6], rows[6:]):
        if any(a[k] != b[k] for k in ('input', 'output', 'cached')):
            raise ValueError('request sizes or hit lengths differ')
    return rows[:6], rows[6:]


def report():
    real, dummy = read()
    for group in (real, dummy):
        start = group[0]['constructor_s']
        requests = sum(r['elapsed_s'] for r in group)
        yield dict(weights=group[0]['weights'], startup=start, requests=requests,
                   pool_gib=group[0]['pool_bytes'] / (1 << 30),
                   combined=start + requests)
    for a, b in zip(real[1:], dummy[1:]):
        yield dict(input=a['input'], cached=a['cached'], real_drafts=a['drafts'],
                   dummy_drafts=b['drafts'], real_decode_s=a['decode_s'],
                   dummy_decode_s=b['decode_s'])


if __name__ == '__main__':
    for row in report():
        print(' '.join(f'{k}={v}' for k, v in row.items()))
