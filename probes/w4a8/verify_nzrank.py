"""Check 43-layer TP8 replay using width-576 W1 and K=320 NZ W2."""
import csv
from pathlib import Path
import sys

import numpy as np
from verify_s4 import read, samples

A = 'qb9+wb5+cmp4+sa2+cp9+win2'
B = 'nz2+early+gs0+dg4+'+A
KEYS = ['nz0', 'nz1', 'nz0+qb9+wb5', 'nz1+qb9+wb5', 'nz1+'+A, B, B+'+sh11x-1']


def trace(root, prefix, seed, mode):
    with (root/f'{prefix}kernels{seed}.csv').open() as f:
        data = list(csv.DictReader(f))
    assert len(data) % 7 == 0 and len(data) > 0
    print('timeline', seed, mode, len(data)//7, 'tasks')
    fast = not mode.startswith('nz0')
    gate = 'dg4' in mode
    targets = [('lx_roll', 43), ('lx_qb8', 43 if 'qb9' in mode else 0),
               ('SparseFlashMla', 0 if 'sa2' in mode else 43), ('lx_window', 5 if 'win2' in mode else 0),
               ('lx_short', 38 if 'sa2' in mode else 0), ('lx_dual_gate', 40 if gate else 0),
               ('lx_nz8_up', 40 if fast else 0), ('lx_nz8_act', 40 if fast else 0),
               ('lx_tokdown', 40 if fast else 0), ('lx_nz8_sum', 40 if fast else 0),
               ('aclnnGroupedMatmulSwigluQuantWeightNzV2_', 3 if fast else 43),
               ('aclnnGroupedMatmulWeightNz_', 3 if fast else 43)]
    for kernel, count in targets:
        selected = [r for r in data if kernel in r['Name']]
        assert len(selected) == 7*count, (kernel, len(selected), count)
        print(' ', kernel, count, 'x', round(sum(float(r['Duration(us)']) for r in selected)/7000, 6), 'ms total')


def compare(root, prefix, seeds, keys, comparisons, count=96, timeline=trace):
    lines = (root/(prefix+'checks.txt')).read_text().splitlines()
    order = []
    groups = []
    for i, seed in enumerate(seeds):
        name = prefix+'rank'+str(seed)
        stop = lines.index(prefix+'rank'+str(seeds[i+1])) if i+1 < len(seeds) else len(lines)
        evidence = lines[lines.index(name)+1:stop]
        assert any(row.startswith('banks 40 GiB ') for row in evidence)
        assert f'completed {count}' in evidence
        assert f'all outputs {count} 43 {count*255*5120} '+' '.join(keys) in evidence
        values = samples(root, name, count, seed)
        assert set(values) == set(keys)|{k+'+b' for k in keys}|{'direct'}
        modes = [k for k in values if k in keys]
        assert list(values) == ['direct', *modes, *[m+'+b' for m in reversed(modes)]]
        order.append(modes)
        for row in read(root, name):
            m = row['mode']
            assert row['layout'] == 'nz'
            assert f'checked nz {m} [0, {count//2}, {count-1}]' in evidence
        if timeline:
            timeline(root, prefix, seed, list(values)[-1])
        groups.append(values)
    assert order[0] == order[1][::-1]
    averaged = []
    print('43 layers ms, seed means, average, pooled P95, P99, max capture gap')
    for k in keys:
        x = np.asarray([[d[k], d[k+'+b']] for d in groups])
        v = x.mean(axis=1)
        averaged.append(v)
        print(k, *(round(float(x), 6) for x in (*v.mean(axis=1), v.mean(), sorted(x.ravel())[int(.95*x.size)],
              sorted(x.ravel())[int(.99*x.size)], np.ptp(x.mean(axis=2), axis=1).max())))
    for i, j in comparisons:
        a, b = averaged[i], averaged[j]
        print(i, 'to', j, 'ms, %, paired wins', round(float((a-b).mean()), 6),
              round(float(100*(1-b.mean()/a.mean())), 4), int((a>b).sum()))


if __name__ == '__main__':
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent
    compare(root, 'nr', (5278, 6349), KEYS, [(0,1), (0,2), (2,3), (1,3), (3,4), (4,5), (4,6), (0,4)])
