"""Verify EP8 screening, the recorded owner rotation, graph coverage and worker timings."""
import json
from pathlib import Path
import statistics as st
import sys
import numpy as np
from ep_rank import busiest


def read(root, name):
    return [json.loads(row) for row in (root / (name+'.jsonl')).read_text().splitlines()]


def routes():
    with np.load(Path(__file__).with_name('routes.npz')) as data:
        for key, e in [('target128',48),('draft128',16)]:
            ids = data[key][:96].astype(np.int32)
            local, distinct, slots = busiest(ids, e*8, 8)
            for rank in range(8):
                rotated, d, s = busiest(ids, e*8, 8, dest=rank)
                assert np.array_equal(np.where(rotated//e == rank, rotated%e, e), local)
                assert np.array_equal(d,distinct) and np.array_equal(s,slots)
                # A rotation must preserve order, repeated IDs and non-local slots.
                delta = (rotated-ids) % (8*e)
                assert np.all(delta == delta[..., :1]) and not np.any(delta % e)
            print(key,'mean distinct/slots',round(distinct.mean(),6),round(slots.mean(),6))


def screen(root, t, seed, rank, layers):
    rows = read(root, 'ep8tune'+str(t))
    e = 48 if t == 6 else 16
    best = None
    for phase in ('up','down','end'):
        if phase == 'up':
            keys = [(w,512,s,4,8) for w in (64,128,192,256,384,768) for s in (0,2,4,6)]
        elif phase == 'down':
            keys = [(best[0],w,best[2],s,8) for w in (256,512,640,1024) for s in (0,2,4,6)]
        else:
            default = 256 if t == 6 else 128
            keys = list(dict.fromkeys([(default,512,2,4,8)] + [(*best[:4],s) for s in (4,5,8)]))
        batch = rows[:1+len(keys)]
        rows = rows[len(batch):]
        assert [tuple(x['modes']) for x in batch] == [()]+keys
        for r in batch:
            assert (r['phase'],r['experts'],r['layers'],r['rank'],r['seed']) == (phase,e,layers,rank,seed)
            assert r['checked'] == 32*layers*t*5120 and len(r['us']) == 32 and min(r['us'])>0
            assert st.mean(r['us']) == r['mean'] and st.median(r['us']) == r['median']
        winner = min(batch[1:], key=lambda r:r['mean'])
        best = tuple(winner['modes'])
        print('T', t, phase, best, 'native vs best us', round(batch[0]['mean'],5), round(winner['mean'],5))
    assert not rows


def worker(root):
    routes()
    screen(root, 6, 8916, 3, 20)
    screen(root, 5, 8174, 5, 18)
    trace = []
    for t, layers, prefix, cases in [(6,40,'epworker',[(5492,1),(2285,7)]),
                                      (5,3,'epdraft',[(4186,5),(5179,0)])]:
        ms = {'native':[], 'ep':[]}
        wins = 0
        slots = 36 if t==6 else 15
        for seed, rank in cases:
            name = prefix+str(seed)
            rows = read(root,name)
            labels = ['native','ep','ep-b','native-b'] if seed%2 == 0 else ['ep','native','native-b','ep-b']
            assert [row['path'] for row in rows] == labels
            for row in rows:
                assert (row['seed'],row['rank'],row['steps'],row['layers']) == (seed,rank,96,layers)
                assert row['busy'] and row['coverage'] == dict(validated=layers,seen=layers,captured=layers,owners=[rank])
                assert row['checked'] == 96*layers*t*5120
                v = row['ms']
                assert len(v) == 96 and min(v)>0 and st.mean(v) == row['mean_ms']
                assert sorted(v)[int(.95*len(v))] == row['p95_ms']
            trace.append(name)
            trace += [f'check {v} 0 0.0' for v in (slots,0,1,slots//2,3)]
            trace.append(f'native and worker eager, T{t-1} fallback, events checked')
            trace += [f'checked {j} {(j+1)*layers*t*5120}' for j in (0,32,64,95)]
            paired = {}
            for path in ms:
                a,b = [r['ms'] for r in rows if r['path'].split('-')[0] == path]
                ms[path].extend(a+b)
                paired[path] = (np.array(a)+np.array(b))/2
                print(t,seed,path,round(st.mean(a+b),6),'capture gap',round(abs(st.mean(a)-st.mean(b)),6))
            wins += int((paired['ep'] < paired['native']).sum())
        for key,v in ms.items():
            print(t,key,'mean/P50/P95/P99',round(st.mean(v),6),
                  *(round(sorted(v)[int(q*len(v))],6) for q in (.5,.95,.99)))
        a,b = [st.mean(v) for v in ms.values()]
        print(t,'saved ms, %, paired wins',round(a-b,6),round(100*(1-b/a),4),wins)
    assert (root/'ep8checks.txt').read_text().splitlines() == trace


if __name__ == '__main__':
    worker(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent)
