"""Recompute INT4 W1 and W2 timings, including duplicate captures."""
from pathlib import Path
import sys

import numpy as np

from verify_hybrid import read


def extra(root, group):
    from verify_p01 import timeline
    checks = (root / f'{group}checks.txt').read_text().splitlines()
    assert checks[0]==group+'3955' and 'completed 96' in checks
    assert any(x.startswith('banks 40 GiB ') for x in checks)
    runs = {key:v for (_,key),v in read(root,group,3955,96).items()}
    assert all(f'checked nz {key} [0, 48, 95]' in checks for key in runs)
    if group=='converted':
        assert 'converted NZ W1 40' in checks
        assert 'conversion checked 96 43 125337600' in checks
        keys = ['slot12','narrow320x2','narrow192x2','narrow192x2+wait']
        reps = 2
        timeline(root/'slimkernels.csv','narrow192x2')
    else:
        assert group=='balanced' and 'mirrored 32 up channels into gate padding' in checks
        keys = ['narrow192x2','narrow192x2+asc','narrow192x2+pto']
        reps = 4
    assert 'all outputs 96 43 125337600 '+' '.join(keys) in checks
    assert len(runs)==1+reps*len(keys) and 'direct' in runs
    print(group,'direct',round(runs['direct'].mean(),6))
    print('mode, capture means, pooled mean, raw P95, ms saved vs first, paired wins')
    order = list(runs)
    for k in keys:
        names = [k]+[k+('_' if k=='slot12' else '+')+a for a in 'bcd'[:reps-1]]
        if group=='balanced':
            assert sum(order.index(key) for key in names)==26
        x = np.array([runs[key] for key in names])
        if k==keys[0]:
            ref = x.mean(axis=0)
        delta = ref-x.mean(axis=0)
        print(k,*(round(z,6) for z in (*x.mean(axis=1),x.mean(),
                 sorted(x.ravel())[int(.95*x.size)],delta.mean())),int((delta>0).sum()))


def verify(root, group):
    if group in ('converted','balanced'):
        return extra(root,group)
    checks = (root / f'{group}checks.txt').read_text().splitlines()
    if group == 'narrow':
        smoke = 'narrow checked 16 3393792'
        outputs = 'slot12 narrow320x2 narrow192x2 narrow320x10 narrow192x10'
        count = 15
    else:
        assert group == 'down'
        smoke = 'mixdown checked 3 14376960'
        outputs = 'narrow320x2 narrow320x2+d0 narrow320x2+d1 narrow320x2+d2 narrow320x2+pto+d2'
        count = 17
    assert smoke in checks
    data = []
    for seed in (831,2479):
        start = checks.index(group+str(seed))
        block = checks[start:checks.index(group+'2479') if seed==831 else len(checks)]
        assert 'completed 96' in block and any(x.startswith('banks 40 GiB') for x in block)
        assert 'mirrored 32 up channels into gate padding' in block
        assert 'all outputs 96 43 125337600 '+outputs in block
        runs = {key:v for (_,key),v in read(root,group,seed,96).items()}
        assert len(runs)==count and all(f'checked nz {k} [0, 48, 95]' in block for k in runs)
        data.append(runs)
    assert data[0].keys()==data[1].keys()
    print(group,'capture count, mean by seed, mean, P95 of per-input averages, P95 of all raw samples, max capture mean gap')
    times = {}
    for k in data[0]:
        if k.endswith(('_b','+b')):
            continue
        repeat = k+('_b' if k=='slot12' else '+b')
        keys = [k,repeat] if repeat in data[0] else [k]
        raw = np.array([[d[key] for key in keys] for d in data])
        x = raw.mean(axis=1)
        times[k] = x
        delta = np.ptp(raw.mean(axis=2),axis=1).max()
        print(k,len(keys),*(round(y,6) for y in (*x.mean(axis=1),x.mean(),sorted(x.ravel())[182],sorted(raw.ravel())[int(.95*raw.size)],delta)))
    pairs = [('slot12','narrow320x2')]
    if group=='narrow':
        pairs.append(('slot12','narrow192x2'))
    if group=='down':
        pairs.extend([('narrow320x2','narrow320x2+wait'),
                      ('narrow320x2+wait','narrow320x2+d0'),
                      ('narrow320x2+d0','narrow320x2+d1'),
                      ('narrow320x2+d1','narrow320x2+d2'),
                      ('narrow320x2','narrow320x2+pto+d2')])
    for a,b in pairs:
        delta = times[a]-times[b]
        print('saved ms',a,b,round(delta.mean(),6),'wins',int((delta>0).sum()))


if __name__=='__main__':
    root = Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent
    for group in sys.argv[2:] or ['narrow','down','converted','balanced']:
        verify(root,group)
