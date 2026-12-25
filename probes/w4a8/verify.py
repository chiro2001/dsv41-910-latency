"""Recheck statistics and the mapping from the preserved routing IDs, on CPU."""
import json
from pathlib import Path
import statistics as st
import numpy as np
from balance import assign

here=Path(__file__).resolve().parent
def data(name):
    return list(map(json.loads,(here/(name+'.jsonl')).read_text().splitlines()))

routes=np.load(here/'routes.npz')
plan=np.load(here/'plan.npz')
for r in data('balance'):
    tag,policy=r['tag'],r['policy']
    x=routes[tag]
    e=48 if tag.startswith('target') else 16
    ids=plan[tag+'_'+policy]
    assert ids.shape==x.shape
    h=[]
    for a,b in zip(x.reshape(-1,x.shape[-1]).tolist(),ids.reshape(-1,ids.shape[-1]).tolist()):
        labels,hits=assign(a,e,policy)
        assert labels==[j for j in b if j!=255]
        h.append(hits)
    assert np.bincount(h).tolist()==r['hist'] and abs(st.mean(h)-r['hits'])<1e-10
print('verified routing',len(plan.files))
for name,num in [('sweep1',99),('mixcheck',20),('chain2',8),('rank',120),('inside',72),('half',32)]:
    rows=data(name)
    assert len(rows)==num
    for x in rows:
        ts=x['ms'] if 'ms' in x else x['us']
        assert min(ts)>0 and abs(st.median(ts)-x['p50'])<1e-8
        assert x['p90']==sorted(ts)[int(.90*len(ts))]
        if 'mean' in x:assert abs(st.mean(ts)-x['mean'])<1e-8 and x['checked']>0
        if 'diff' in x:assert not x['diff'] and x['checked']>0
    print('verified',name,len(rows))
    if name in ('rank','half','inside'):
        d={(x['prompt'],x['policy'],x['tag'],x['method']):x['mean'] for x in rows}
        for p,pol in sorted(set((p,pol) for p,pol,t,k in d)):
            best=[]
            for t in ['target','draft']:
                best.append(min((v,k) for (pr,r,tag,k),v in d.items() if (pr,r,tag)==(p,pol,t) and k.endswith('t8')))
            print(p,pol,best[0][1],best[1][1],round(sum(z[0] for z in best),4))
for name in ("stack8","stack1","stackpair","layout8","layoutpair","confirm"):
    rows=data(name)
    assert len(rows)>=3
    ref=next(x for x in rows if x['fused']==0)
    for x in rows:
        z=x['ms']
        assert len(z)==(128 if name=="confirm" else 96) and abs(st.mean(z)-x['mean'])<1e-7
        assert abs(st.median(z)-x['p50'])<1e-7
        assert abs(sorted(z)[int(.95*len(z))]-x['p95'])<1e-7
        diff=[u-v for u,v in zip(ref['ms'],z,strict=True)]
        print(name,x['fused'],x['policy'],round(x['mean'],4),round(x['p95'],3),
              'delta',round(st.mean(diff),4),'wins',sum(y>0 for y in diff))
