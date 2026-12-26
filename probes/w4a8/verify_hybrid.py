"""Offline checks of the PTODSL/Ascend C comparisons, no NPU packages."""
import json
from pathlib import Path
import statistics as st
import sys
import numpy as np


def read(d,name,seed,n):
    data={}
    for line in (d/f'{name}{seed}.jsonl').read_text().splitlines():
        r=json.loads(line)
        assert r['seed']==seed
        x=r['us' if n==61 else 'ms']
        assert len(x)==n and min(x)>0 and st.mean(x)==r['avg']
        if n==61:
            assert st.median(x)==r['median']
        else:
            assert r['p95']==sorted(x)[91] and r['layout']=='nz'
        key=(r.get('t'),r['mode'])
        assert key not in data
        data[key]=np.array(x)
    return data


def validate(root):
    trials=list(map(json.loads,(root/'rolling_hw.jsonl').read_text().splitlines()))
    assert len(trials)==2
    for i,trial in enumerate(trials,1):
        assert trial==dict(rounds=i,seeds=6,compared_including_unused=24576,errors=0)
    checks=(root/'hybridchecks.txt').read_text().splitlines()
    assert 'front checked 6 6475920' in checks and 'front checked 5 6445176' in checks
    print('rolling MIX matched',sum(t['compared_including_unused'] for t in trials))
    micro=[]
    whole=[]
    for seed in (831,2479):
        u=read(root,'hybrid',seed,61)
        assert len(u)==14
        for t,total in [(5,6865800),(6,8238960)]:
            assert all(f'checked {seed} {t} {i} 7 {total}' in checks for i in (0,1))
        micro.append(u)
        x=read(root,'front',seed,96)
        assert len(x)==13
        j=checks.index('front'+str(seed))
        block=checks[j:checks.index('front2479') if seed==831 else len(checks)]
        assert 'completed 96' in block and any(k.startswith('banks 40 GiB') for k in block)
        assert 'all outputs 96 43 125337600 slot12 slot12_asc_front slot12_pto_front slot12_pto_early' in block
        assert all(f'checked nz {k} [0, 48, 95]' in block for _,k in x)
        whole.append({k:v for (_,k),v in x.items()})
    print('mHC+QKV, microseconds per layer, median per seed and combined')
    assert micro[0].keys()==micro[1].keys() and whole[0].keys()==whole[1].keys()
    for key,x in micro[0].items():
        y=micro[1][key]
        print(*key,*(round(st.median(v),5) for v in [x,y,np.concatenate([x,y])]))
    def aggregate(k):
        key='slot12' if k=='stock' else 'slot12_'+k
        other=key+('_b' if k=='stock' else '+b')
        return np.stack([(d[key]+d[other])/2 for d in whole])
    ref=aggregate('stock')
    print('43-layer ms, average of both captures for each input, mean per seed, pooled mean and P95')
    for k in ['stock','asc_early','pto_early','asc_front','pto_front']:
        times=aggregate(k)
        print(k,*(round(z,6) for z in (*times.mean(1),times.mean(),sorted(times.flatten())[182])))
    for family in ('asc','pto'):
        diff=aggregate(family+'_front')-aggregate(family+'_early')
        print(family,'fusion delta (ms)',round(diff.mean(),6))
    print('direct',round(np.stack([d['direct'] for d in whole]).mean(),6))
    for k in ('pto_serial','pto_overlap'):
        print(k,'single capture mean',round(np.stack([d['slot12_'+k] for d in whole]).mean(),6))


if __name__=='__main__':
    validate(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent)
