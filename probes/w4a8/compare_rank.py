"""Check paired TP8 rank experiments with reversed graph capture order."""
import csv
import statistics as st
import sys
from pathlib import Path

import numpy as np
from verify_s4 import read,samples


QB='s4_13x2+flat0x0+early+qb9'
SEEDS=(831,2479)


def compare(root,tag,keys,lines,*,seeds=SEEDS,trace=None,count=96,packed=(),profiled=None):
    data=[]
    order=[]
    for i,seed in enumerate(seeds):
        name=tag+'rank'+str(seed)
        stop=lines.index(tag+'rank'+str(seeds[i+1])) if i+1<len(seeds) else len(lines)
        block=lines[lines.index(name)+1:stop]
        assert 'S4 staged 144 40 47815065600' in block and f'completed {count}' in block
        assert f'all outputs {count} 43 {count*255*5120} '+' '.join(keys) in block
        d=samples(root,name,count,seed)
        assert set(d)==set(keys)|{k+'+b' for k in keys}|{'direct','narrow192x2'}
        if packed:assert 'staged W2 640 40 25165824000' in block
        listed=[]
        expected=['direct','narrow192x2']
        for w2 in (False,True):
            group=[k for k in d if k in keys and (k in packed)==w2]
            listed.append(group)
            expected+=group+[k+'+b' for k in reversed(group)]
        order.append(listed)
        assert list(d)==expected
        for row in read(root,name):
            k=row['mode']
            layout='s4d' if k.removesuffix('+b') in packed else ('s4' if k.startswith('s4_') else 'nz')
            assert row['layout']==layout and f'checked {layout} {k} [0, {count//2}, {count-1}]' in block
        data.append(d)
        if trace:
            with (root/f'{tag}kernels{seed}.csv').open() as fp:
                rows=list(csv.DictReader(fp))
            # The JSON records are grouped by layout. The profiler follows --modes.
            mode=profiled[i] if profiled else list(d)[-1]
            assert mode in d
            trace(rows,seed,mode)
    assert all(a==b[::-1] for a,b in zip(order[0],order[1],strict=True))
    print('43 layers ms, seed means, mean, pooled P95, max capture gap, wins, saving ms, saving %')
    for k in [*keys,'direct','narrow192x2']:
        a=np.array([[d[k],d[k+'+b']] if k in keys else [d[k]] for d in data])
        v=a.mean(axis=1)
        if k==keys[0]:ref=v
        print(k,*(round(float(x),6) for x in (*v.mean(axis=1),v.mean(),sorted(a.ravel())[int(.95*a.size)],
              np.ptp(a.mean(axis=2),axis=1).max())),int((v<ref).sum()),round(float(ref.mean()-v.mean()),6),
              round(float(100*(1-v.mean()/ref.mean())),4))


def verify_gate(root):
    lines=(root/'gschecks.txt').read_text().splitlines()
    assert lines[:6]==[f'split checked {j} {i*89651520} []'
                       for i,j in enumerate((-1,0,8,16,24,31),1)]
    rows=read(root,'gsscreen')
    assert [r['mode'] for r in rows]==list(range(-1,12))
    for r in rows:
        assert r['layers']==40 and r['seed']==1893 and len(r['us'])==32
        assert min(r['us'])>0 and r['median']==st.median(r['us'])
    print('gate per layer us',[(r['mode'],round(r['median'],4)) for r in rows])
    def trace(rows,seed,k):
        assert len(rows)==808*7
        name='lxr_flat_gate' if k==QB+'+b' else 'lx_split_gate'
        g=[r for r in rows if name in r['Name']]
        assert len(g)==40*7
        assert all(r['Block Num']=='20' and r['Mix Block Num']=='40' for r in g)
        print(seed,k,'gate ms/replay',round(sum(float(r['Duration(us)']) for r in g)/7000,5))
    compare(root,'gs',[QB,QB+'+gs0',QB+'+gs4',QB+'+gs6'],lines,trace=trace)


if __name__=='__main__':
    verify_gate(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent)
