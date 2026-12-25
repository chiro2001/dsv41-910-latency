"""Summarize the paired randomized trials and check the saved aggregates."""
from pathlib import Path
import json,statistics as st
from timeline import report

def rows(name):
    with open(Path(name).with_suffix('.jsonl')) as fp:
        return [json.loads(s) for s in fp]

def paired(names):
    times={}
    for name in names:
        cases=rows(name)
        assert len({row['mode'] for row in cases})==len(cases)
        assert not times or set(times)=={row['mode'] for row in cases}
        for row in cases:
            x=row['ms']
            assert row['live'] and row['policy']=='tp'
            assert abs(row['avg']-st.mean(x))<1.e-7 and row['p50']==st.median(x)
            assert row['p95']==sorted(x)[int(.95*len(x))]
            if 'pair_ms' in row:
                assert x==list(map(max,zip(*row['pair_ms'])))
            assert min(x)>0
            times.setdefault(row['mode'],[]).extend(x)
    base=times['base']
    print(*names, 'n',len(base),'mean p50 p95 saved saved% wins_vs_base')
    for mode,x in times.items():
        assert len(base)==len(x)
        print(mode,*[round(y,4) for y in (st.mean(x),st.median(x),sorted(x)[int(.95*len(x))],
                        st.mean(base)-st.mean(x),100*(1-st.mean(x)/st.mean(base)))],
              sum(v<b for v,b in zip(x,base)))
    print('winner by mean',min(times,key=lambda k:st.mean(times[k])))
    return times

if __name__=='__main__':
    for r in rows('woeval'):
        if r['mode']=='c':
            assert r['stats'][0]==0 and r['stats'][1]==5*40*r['t']*1024
            print('Wo_A',r['t'],r['median'],r['stats'])
    for r in rows('gatev'):
        assert r['changed']==r['maxerr']==0
        print('gate',r['t'],r['p50'],r['numel'])
    for tag in ('target','draft'):
        runs=[r for r in rows('tpbench') if r['tag']==tag]
        assert len(runs)==12 and all(r['check']=='vllm' for r in runs)
        best=min(runs,key=lambda v:v['avg'])
        print(tag,best['mode'],best['avg'])
    for names in (['best1','best2'],['pairproof','pairlive'],['tilelive'],['pairtile','pairtile2']):
        paired(names)
    for name in ['epkernels.csv','bestkernels.csv']:
        report(name)
