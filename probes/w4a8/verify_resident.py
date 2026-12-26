"""Verify TP8 W1 activation reuse and inverse RoPE fusion experiments."""
from pathlib import Path
import sys
import statistics as st
from compare_rank import read,samples,compare,QB


def verify(root):
    b=QB+'+gs0'
    keys=[b+s for s in ('','+res1','+res12','+res13','+res15','+res13+inv11')]
    lines=(root/'reschecks.txt').read_text().splitlines()
    assert lines[:5]==[f'resident checked {j} 24 1658880' for j in (0,8,16,24,31)]
    assert lines[5:15]==[f'inverse checked {t} {j} 12 {40*t*1024} {40*t*4096}'
                         for t in (6,5) for j in (0,8,16,24,31)]
    d=samples(root,'resscreen',32,2625)
    assert set(d)==set(range(-1,24))
    print('W1 40 layers ms',[(k,round(float(d[k].mean()),5)) for k in (-1,1,12,13,15)])
    inv=read(root,'invscreen')
    assert [(r['t'],r['mode']) for r in inv]==[(t,i) for t in (6,5) for i in range(-1,12)]
    for r in inv:
        assert len(r['us'])==32 and min(r['us'])>0 and r['seed']==3872+r['t']
        assert r['median']==st.median(r['us'])
    for t in (6,5):
        print('inverse+Wo_A us',t,[(r['mode'],round(r['median'],4)) for r in inv if r['t']==t and r['mode'] in (-1,11)])
    def trace(rows,seed,k):
        assert len(rows)==808*7
        name='lx_flat_up' if k==b+'+b' else 'lx_resident'
        g=[r for r in rows if name in r['Name']]
        assert len(g)==40*7
        assert all(r['Block Num']=='24' and r['Mix Block Num']=='0' for r in g)
        print(seed,k,'W1 ms/replay',round(sum(float(r['Duration(us)']) for r in g)/7000,5))
    compare(root,'res',keys,lines,trace=trace)


if __name__=='__main__':
    verify(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent)
