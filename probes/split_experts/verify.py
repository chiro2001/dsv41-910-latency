"""CPU checks for the four local routed-expert shapes and the EP2 x TP4 sweep."""
from collections import Counter
import json
import math
from pathlib import Path
import random
import statistics as st

ROOT = Path(__file__).resolve().parent


def records(file, count, layers, seed):
    rows = [json.loads(line) for line in (ROOT / file).read_text().splitlines()]
    indices = random.Random(seed).sample(range(256),count)
    for r in rows:
        assert r['grid'] in (20,24) and r['ep'] in (1,2,4,8)
        assert 0 <= r['rank'] < r['ep'] and not r['fixed'] and r['seed']==seed
        assert r['layers']==layers and r['indices']==indices and r['length'] in (128,2048)
        assert r['part']==('both' if len(layers)==2 else 'target')
        assert r['checked']==sum(a*b for a,b in zip(layers,[6,5]))*5120*count
        assert len(r['ms'])==count and all(0<t<100 and math.isfinite(t) for t in r['ms'])
        assert r['mean']==st.mean(r['ms']) and r['median']==st.median(r['ms'])
        assert 0<r['peak_gib']<64
        if r['config'] is not None:
            assert len(r['config'])==2
            for u,d,s,t,z in r['config']:
                assert u in range(8 if r['ep']==2 else 10) and d in range(8)
                assert s in range(8) and t in range(8) and z in (4,5,8)
    return rows


def p95(r):
    times=r['ms']
    return sorted(times)[math.ceil(.95*len(times))-1]


def wins(a,b):
    assert len(a['ms'])==len(b['ms']) and a['indices']==b['indices']
    return sum(x<y for x,y in zip(a['ms'],b['ms']))


def baseline(grid):
    rows=records(f'base_6147_{grid}.jsonl',96,[40,3],6147)
    keyed={(r['ep'],r['length'],r['config'] is not None):r for r in rows}
    assert len(keyed)==len(rows)==16
    for ep in (1,2,4,8):
        for length in (128,2048):
            native=keyed[ep,length,False]
            fast=keyed[ep,length,True]
            assert native['grid']==fast['grid']==grid
            assert native['rank']==fast['rank']==(0 if ep==1 else 1)
            # EP1 uses the fixed T6 resident + T5 NZ worker. Its EP tuple is unused.
            if ep!=1:
                assert fast['config'][0]==[1,3,0 if grid==20 else 6,4,4]
                assert fast['config'][1]==([8,1,2,2,5] if grid==20 and ep!=2 else [3,1,6,2,4])
            print(grid,ep,length,*(round(x,5) for x in (native['mean'],fast['mean'],p95(fast))),
                  wins(fast,native),'/',len(fast['ms']))


def screen():
    rows=records('screen_2.jsonl',24,[12],3298)
    assert len(rows)==132
    for grid in (20,24):
        all_configs=[]
        for r in rows:
            assert r['ep']==2 and r['rank']==0 and r['length']==128
            if r['grid']==grid and r['config']:
                assert r['config'][1]==[3,1,6,2,4]
                all_configs.append(tuple(r['config'][0]))
        sched=0 if grid==20 else 6
        expected=[(a,3,m,4,4) for a in range(8) for m in (0,2,4,6)]
        expected.extend((1,a,sched,m,4) for a in range(8) for m in (0,2,4,6))
        assert Counter(all_configs)==Counter(expected)
        assert sum(r['grid']==grid and not r['config'] for r in rows)==2


def tuning(grid):
    rows=records(f'tune_8391_{grid}_2.jsonl',128,[40,3],8391)
    assert len(rows)==12
    for length in (128,2048):
        by_mode={tuple(r['config'][0]) if r['config'] else None:r for r in rows if r['length']==length}
        assert len(by_mode)==6 and None in by_mode
        assert all(r['grid']==grid and r['ep']==2 and r['rank']==1 for r in by_mode.values())
        baseline=by_mode[(1,3,0 if grid==20 else 6,4,4)]
        new=by_mode[(2,5,2 if grid==20 else 4,4,4)]
        print('EP2 tuned',grid,length,'base / tuned / tuned P95 / matched wins',
              *(round(x,5) for x in (baseline['mean'],new['mean'],p95(new))),wins(new,baseline))


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    print('Cube blocks | EP groups | length | native mean / candidate mean / P95 ms / paired wins')
    for grid in (20,24):
        baseline(grid)
        tuning(grid)
    screen()
    print('PASS split expert archive')
