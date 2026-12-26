"""Offline coverage of flat Top-K, W2 tuning and rank-local 43 layer captures."""
from pathlib import Path
import sys
import csv
import numpy as np
from verify_s4 import samples,read
from verify_p01 import timeline


def verify(root):
    lines=(root/'flatchecks.txt').read_text().splitlines()
    assert lines[:4]==[f'w2 checked {i} 32 368640' for i in (1,2,3,6)]
    assert lines[4:7]==[f'screen checked {i} 32 14745600' for i in (0,16,31)]
    assert lines[7]=='flat checked 3 9513504'
    screen=samples(root,'w2screen',32,612)
    assert set(screen)=={'slots12'}|{f'w2_{i}x{p}' for i in range(8) for p in (0,2,8,10)}
    print('W2 screen ms',[(k,round(screen[k].mean(),5)) for k in ('slots12','w2_1x8','w2_1x0')])
    keys='s4_13x2 s4_13x2+w21x8 s4_13x2+flat1x0 s4_13x2+flat0x0 s4_13x2+flat0x0+early s4_13x2+early'
    groups=[]
    for seed in (831,2479):
        name='flatrank'+str(seed)
        end='flatrank2479' if seed==831 else 'flatrank3955'
        block=lines[lines.index(name)+1:lines.index(end)]
        assert 'S4 staged 144 40 47815065600' in block and 'completed 96' in block
        assert 'all outputs 96 43 125337600 '+keys in block
        data=samples(root,name,96,seed)
        assert set(data)==set(keys.split())|{k+'+b' for k in keys.split()}|{'direct','narrow192x2'}
        for row in read(root,name):
            k=row['mode']
            layout='s4' if k.startswith('s4_') else 'nz'
            assert row['layout']==layout and f'checked {layout} {k} [0, 48, 95]' in block
        groups.append(data)
    print('43 layers, ms, seed means, mean, P95, max capture gap, paired wins vs s4_13x2')
    means={}
    for k in [*keys.split(),'direct','narrow192x2']:
        raw=np.array([[d[k],d[k+'+b']] if k+'+b' in d else [d[k]] for d in groups])
        x=means[k]=raw.mean(axis=1)
        print(k,*(round(v,6) for v in (*x.mean(axis=1),x.mean(),sorted(raw.ravel())[int(.95*raw.size)],
              np.ptp(raw.mean(axis=2),axis=1).max())),int((x<means['s4_13x2']).sum()))
    timeline(root/'flatkernels.csv','s4_13x2+early')


def confirm(root):
    lines=(root/'flatchecks.txt').read_text().splitlines()
    block=lines[lines.index('flatrank3955')+1:]
    keys='s4_13x2 s4_13x2+early s4_13x2+flat0x0+early s4_13x2+flat0x0+early+kv s4_13x2+flat0x2+early s4_13x2+flat2x0+early s4_13x2+flat1x0+early'
    assert 'all outputs 96 43 125337600 '+keys in block and 'completed 96' in block
    assert 'S4 staged 144 40 47815065600' in block
    data=samples(root,'flatrank3955',96,3955)
    assert set(data)==set(keys.split())|{k+'+b' for k in keys.split()}|{'direct','narrow192x2'}
    for row in read(root,'flatrank3955'):
        k=row['mode']
        layout='s4' if k.startswith('s4_') else 'nz'
        assert row['layout']==layout and f'checked {layout} {k} [0, 48, 95]' in block
    print('3955, mean, P95, capture gap, paired wins vs s4_13x2')
    for key in keys.split():
        raw=np.array([data[key],data[key+'+b']])
        if key=='s4_13x2':
            ref=raw.mean(axis=0)
        print(key,round(raw.mean(),6),sorted(raw.ravel())[182],round(np.ptp(raw.mean(axis=1)),6),
              int((raw.mean(axis=0)<ref).sum()))
    with (root/'flatbestkernels.csv').open() as f:
        rows=list(csv.DictReader(f))
    assert not any('lx_split_dispatch6' in r['Name'] for r in rows)
    for op,count in [('lxr_flat_gate',40),('lx_flat_up',40),('lx_flat_act',40),('lx_flat_down',40),
                     ('lx_split_dispatch5',3),('lx_restore',43)]:
        times=[float(r['Duration(us)']) for r in rows if op in r['Name']]
        assert len(times)==count*7,(op,len(times))
        print(op,len(times)//7,round(sum(times)/7000,4),'ms/replay')
    print('tasks per replay',len(rows)/7)
    d=[samples(root,'flatrank'+str(i),96,i) for i in (831,2479,3955)]
    def values(key):
        return np.array([[row[t] for t in (key,key+'+b')] for row in d])
    base=values('s4_13x2')
    best=values('s4_13x2+flat0x0+early')
    wins=int((best.mean(axis=1)<base.mean(axis=1)).sum())
    print('3 seeds, base, flat, saved, pct, P95, paired wins/288',
          *(round(x,6) for x in (base.mean(),best.mean(),base.mean()-best.mean(),
          100*(1-best.mean()/base.mean()),sorted(best.ravel())[int(.95*best.size)])),wins)


if __name__=='__main__':
    root=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent
    verify(root)
    confirm(root)
