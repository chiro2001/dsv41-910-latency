"""Reject incomplete launches and compare paired device events from the W2 probe."""
from pathlib import Path
import argparse
import json

import numpy as np

NAMES = ['separate','all_fix','paired','early','prefix','local_one','local_five']


def validate(row):
    if not isinstance(row,dict) or type(row.get('group')) is not int or row['group'] not in (1,2,8):
        raise ValueError('Invalid group')
    raw=row.get('times')
    if (not isinstance(raw,list) or not raw or not isinstance(raw[0],list)
            or len(raw[0]) not in (3,5,7)
            or any(not isinstance(t,list) or len(t)!=len(raw[0]) or
                   any(type(v) not in (int,float) for v in t) for t in raw)):
        raise ValueError('Invalid timing shape or type')
    a=np.asarray(raw)
    if a.dtype.kind not in 'fiu' or not np.all(np.isfinite(a) & (a>0)):
        raise ValueError('Invalid timing')
    steps,modes=a.shape
    if type(row.get('checked')) is not int or row['checked']!=(steps+3)*40*6*5120:
        raise ValueError('Missing correctness check')
    calls=row.get('calls')
    if not isinstance(calls,list) or len(calls)!=modes or any(type(n) is not int for n in calls):
        raise ValueError('Invalid replay counters')
    # Older 3/5/7-mode records did not persist the requested pair count.
    # Each step has a correctness replay and a warm pair. The diagnostic
    # replay runs only on fused variants, after four unmeasured launches.
    pairs=row.get('pairs',(calls[0]-4-3*steps)//(2*steps))
    if type(pairs) is not int or pairs<2:
        raise ValueError('Invalid pair count')
    base=4+steps*(3+2*pairs)
    if calls!=[base]+[base+steps]*(modes-1) or (base+steps)*40>np.iinfo(np.int32).max:
        raise ValueError('Missing diagnostic or timing replay')
    return a.astype(float,copy=False)


def summarize(root):
    paths=sorted(root.glob('rank*.json'))
    if not paths or paths[0].name!='rank0.json':
        raise ValueError('Missing rank zero')
    first=json.loads(paths[0].read_text())
    a=validate(first)
    steps,modes=a.shape
    ranks=range(first['group'])
    if (paths!=[root/f'rank{i}.json' for i in ranks]
            or sorted(root.glob('log*.npy'))!=[root/f'log{i}.npy' for i in ranks]):
        raise ValueError('Missing or unexpected rank files')
    for path in paths[1:]:
        row=json.loads(path.read_text())
        validate(row)
        if row!=first:
            raise ValueError('Inconsistent peer summary')
    for i in range(first['group']):
        x=np.load(root/f'log{i}.npy',allow_pickle=False)
        if x.dtype!=np.int64 or x.shape!=(steps,modes,40,60,16) or x[:,0].any():
            raise ValueError('Invalid diagnostic dimensions')
        for m in range(1,modes):
            cube=x[:,m,:,:20,:4]
            vec=x[:,m,:,20:(44 if m in (1,6) else 60),:]
            marks=[0,1,2,3,5,6,7,8] if m!=4 else [0,1,4,2,3,5,6,7,8]
            if (np.any(cube[...,0]<=0) or np.any(cube[...,1:]<cube[...,:-1])
                    or np.any(vec[...,0]<=0) or np.any(vec[...,marks[1:]]<vec[...,marks[:-1]])):
                raise ValueError(('Invalid clock',i,m))
    return dict(peers=len(paths),steps=steps,checked=first['checked']*len(paths),modes=NAMES[:modes],
                means=a.mean(0).round(5).tolist(),wins=(a[:,0:1]>a[:,1:]).sum(0).tolist(),
                per_layer_delta_us=((a[:,1:]-a[:,0:1]).mean(0)*25).round(3).tolist())


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('paths',nargs='+',type=Path)
    for path in cli.parse_args().paths:
        print(json.dumps(summarize(path)))
