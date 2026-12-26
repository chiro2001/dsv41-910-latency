"""Recompute Q_B standalone, graph and queued-dispatch coverage."""
import csv
from pathlib import Path
import statistics as st
import sys
import numpy as np
from verify_s4 import samples,read


def verify(root):
    base='s4_13x2+flat0x0+early'
    keys=[base]+[base+'+qb'+str(i) for i in (1,6,7,9)]
    lines=(root/'qbchecks.txt').read_text().splitlines()
    assert lines[:10]==[f'qb8 checked {t} {i} 12 {t*4096*40}' for t in (6,5) for i in (0,8,16,24,31)]
    screen=read(root,'qbscreen')
    assert len(screen)==26
    for t in (6,5):
        data={r['mode']:r for r in screen if r['t']==t}
        assert set(data)==set(range(-1,12))
        for r in data.values():
            assert r['layers']==40 and r['seed']==858+t and len(r['us'])==32
            assert min(r['us'])>0 and r['median']==st.median(r['us'])
        print('T',t,'median us',[(i,round(data[i]['median'],4)) for i in (-1,6,7,9)])
    worker=read(root,'qbworker')
    assert worker==[dict(t=t,mode=m,replays=16,query_values=16*t*4096,capture=True,errors=0)
                    for t in (6,5) for m in (6,7,9)]
    groups=[]
    for seed in (831,2479):
        name='qbrank'+str(seed)
        block=lines[lines.index(name)+1:lines.index('qbrank2479') if seed==831 else None]
        assert 'S4 staged 144 40 47815065600' in block and 'completed 96' in block
        assert 'all outputs 96 43 125337600 '+' '.join(keys) in block
        d=samples(root,name,96,seed)
        assert set(d)==set(keys)|{k+'+b' for k in keys}|{'direct','narrow192x2'}
        for row in read(root,name):
            k=row['mode']
            layout='s4' if k.startswith('s4_') else 'nz'
            assert row['layout']==layout and f'checked {layout} {k} [0, 48, 95]' in block
        groups.append(d)
        with (root/f'qbkernels{seed}.csv').open() as fp: ops=list(csv.DictReader(fp))
        assert len(ops)==7*808
        qb=[r for r in ops if 'lx_qb8' in r['Name']]
        assert len(qb)==43*7 and all(r['Block Num']=='16' and r['Mix Block Num']=='32' for r in qb)
        print(seed,'Q_B ms/replay',round(sum(float(r['Duration(us)']) for r in qb)/7000,5))
    print('43 layers ms, 831, 2479, mean, P95, max capture gap, paired wins, reduction %')
    for k in keys+['direct','narrow192x2']:
        a=np.array([[d[k],d[k+'+b']] if k in keys else [d[k]] for d in groups])
        v=a.mean(axis=1)
        if k==base:ref=v
        print(k,*(round(float(x),6) for x in (*v.mean(axis=1),v.mean(),sorted(a.ravel())[int(.95*a.size)],
              np.ptp(a.mean(axis=2),axis=1).max())),int((v<ref).sum()),round(100*(1-v.mean()/ref.mean()),4))


if __name__=='__main__':
    verify(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent)
