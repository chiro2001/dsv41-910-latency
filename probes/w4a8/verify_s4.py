"""Check S4 codegen, coverage and paired measurements from archived output."""
import json
from pathlib import Path
import statistics as st
import sys
import numpy as np
from verify_p01 import timeline


def read(root,name):
    return list(map(json.loads,(root/(name+'.jsonl')).read_text().splitlines()))


def samples(root,name,count,seed):
    data={}
    for row in read(root,name):
        x=row['ms']
        assert row['seed']==seed and len(x)==count and min(x)>0 and max(x)<200
        assert st.mean(x)==row['avg'] and sorted(x)[int(.95*count)]==row['p95']
        assert row['mode'] not in data
        data[row['mode']]=np.array(x)
    return data


def main(root):
    assert read(root,'s4asm')==[dict(target=a,kind=k,ops=[op]*2)
        for a in ('a2','a3') for k,op in [('stock','MMAD.s8'),('extended','MMAD.s4')]]
    hw,=read(root,'s4hw')
    assert hw==dict(target='a3',cases=20,m=16,n=192,k_s4=512,k_s8=256,s8_checked=61440,
                    s4_checked=61440,w4a8_checked=30720,s8_s4_differences=61437,errors=0)
    lines=(root/'s4checks.txt').read_text().splitlines()
    assert lines[0]=='s4 checked 88 14598144'
    assert lines[1:4]==[f'screen checked {i} 88 1658880' for i in (0,16,31)]
    screen=samples(root,'s4screen',32,612)
    assert set(screen)=={'narrow192x2'}|{f's4_{v}x{p}' for v in range(22) for p in (0,2,4,6)}
    print('W1 screen ms',[(k,round(screen[k].mean(),5)) for k in ('narrow192x2','s4_12x2','s4_13x2')])
    keys='narrow192x2 s4_0x2 s4_1x2 s4_12x2 s4_13x2 s4_12x0 s4_13x0'
    groups=[]
    for seed in (831,2479):
        name='s4rank'+str(seed)
        block=lines[lines.index(name)+1:lines.index('s4rank2479') if seed==831 else None]
        assert 'S4 staged 144 40 47815065600' in block and 'completed 96' in block
        assert 'all outputs 96 43 125337600 '+keys in block
        data=samples(root,name,96,seed)
        assert set(data)==set(keys.split())|{k+'+b' for k in keys.split()}|{'direct'}
        for row in read(root,name):
            k=row['mode']
            layout='s4' if k.startswith(('s4_12','s4_13')) else 'nz'
            assert row['layout']==layout and f'checked {layout} {k} [0, 48, 95]' in block
        groups.append(data)
    print('43 layer ms, seed means, mean, P95, max capture gap, paired wins vs narrow')
    means={}
    for k in [*keys.split(),'direct']:
        raw=np.array([[d[k]] if k=='direct' else [d[k],d[k+'+b']] for d in groups])
        x=means[k]=raw.mean(axis=1)
        print(k,*(round(v,6) for v in (*x.mean(axis=1),x.mean(),sorted(raw.ravel())[int(.95*raw.size)],
              np.ptp(raw.mean(axis=2),axis=1).max())),int((x<means['narrow192x2']).sum()))
    timeline(root/'s4kernels.csv','s4_12x2')


if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent)
