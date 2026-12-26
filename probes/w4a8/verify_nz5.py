"""Offline verification of T5 and narrow-plane screening, and 43-layer comparisons."""
import csv
import json
from pathlib import Path
import statistics as st
import sys

from verify_nzrank import A, compare


def rows(path):
    return list(map(json.loads, path.read_text().splitlines()))


def verify_screen(root):
    raw = rows(root/'nz64screen.jsonl')
    assert [r['mode'] for r in raw] == list(range(-1, 48))
    for r in raw:
        v = r['us']
        assert len(v) == 32 and min(v) > 0 and r['seed'] == 7468 and r['checked'] == 5*40*72*576
        assert st.median(v) == r['median'] and st.mean(v) == r['mean']
    print('T6 W1, 192 / best 64 median us', raw[0]['median'], min(r['median'] for r in raw[1:]))
    raw = rows(root/'nz5screen.jsonl')
    assert len(raw) == 33 + 33 + 2*7
    best = None
    for phase, seed in (('up', 3071), ('down', 3256), ('confirm', 8382), ('confirm', 6741)):
        group = [r for r in raw if r['phase'] == phase and r['seed'] == seed]
        keys = [[0]]
        if phase == 'up':
            keys += [[320, 1, i, 3] for i in range(32)]
        elif phase == 'down':
            keys += [[k, 1, best[0], j] for k in (288, 320) for j in range(16)]
        else:
            keys += [[k, q, best[0], d] for k, d in ((288, best[1]), (320, best[2])) for q in range(3)]
        assert [r['key'] for r in group] == keys
        for r in group:
            v = r['us']
            assert r['layers'] == 24 and len(v) == (96 if phase=='confirm' else 32) and min(v)>0
            assert r['checked'] == len(v)*24*5*5120
            assert st.median(v) == r['median'] and st.mean(v) == r['mean']
        def pick(k):
            return min((r for r in group if r['key'][0] == k), key=lambda r:r['median'])
        if phase == 'up':
            best = [pick(320)['key'][2]]
        elif phase == 'down':
            best += [pick(k)['key'][3] for k in (288,320)]
        else:
            for k in (0,288,320):
                d = pick(k)
                print('T5 micro median us', seed, d['key'], round(d['median'], 5))


B = 'nz5+early+gs0+dg4+'+A
KEYS = ['nz1+qb9+wb5', 'nz3+qb9+wb5', 'nz1+'+A, 'nz3+'+A, 'nz4+'+A, B, B+'+sh11x-1', 'nz4+'+A+'+sh11x-1']


def trace(root, prefix, seed, mode):
    with (root/f'{prefix}kernels{seed}.csv').open() as f:
        data = list(csv.DictReader(f))
    assert len(data)%7 == 0 and len(data) > 0
    print('timeline', seed, mode, len(data)//7, 'tasks')
    end = mode.startswith('nz4')
    for name, count in [('lx_roll',43),('lx_qb8',43),('SparseFlashMla',0 if end else 43),
                        ('lx_short',38 if end else 0), ('lx_window',5 if end else 0),
                        ('lx_nz8_up',40),('lx_nz8_sum',0 if end else 40),('lx_flat_end',40 if end else 0),
                        ('lx_nz5_up',3),('lx_nz5_act',3),('lx_nz5_pad',3),('lx_nz5_sum',3),
                        ('aclnnGroupedMatmul',0)]:
        group = [r for r in data if name in r['Name']]
        assert len(group) == count*7, (name,len(group))
        print(' ',name,count,round(sum(float(r['Duration(us)']) for r in group)/7000,5),'ms')


if __name__ == '__main__':
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent
    verify_screen(root)
    compare(root, 'nd', (1239,7612), KEYS, [(0,1),(2,3),(3,4),(4,5),(4,6),(4,7),(2,4)], timeline=trace)
