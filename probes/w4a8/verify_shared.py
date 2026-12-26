"""Check the shared-expert paths and their paired 43-layer replay results."""
import statistics as st
import sys
from pathlib import Path
from compare_rank import read,compare
from verify_pair import SR

RX=SR+'+wb5'
MODES=('','+dg1','+sh1x1','+dg1+sh1x1','+dg4+sh1x1','+dg1+sh3x1','+dg1+sh1x3','+dg1+sh7x3','+dg1+sh11x3')

SPLIT=('','+dg1','+dg4','+dg1+sh1x-1','+dg1+sh7x-1','+dg1+sh11x-1',
       '+dg1+sh-1x1','+dg1+dh3x1','+dh3x1','+dg4+dh3x1')


def verify(root):
    keys=[RX+s for s in MODES]
    lines=(root/'shchecks.txt').read_text().splitlines()
    assert lines[:6]==[f'dual checked {j} {i*52200000} []' for i,j in enumerate((-1,0,8,16,24,31),1)]
    size=576+288+1+5120
    assert lines[6:16]==[f'shared checked {t} {j} 26 {i*26*40*t*size}' for t in (6,5)
                          for i,j in enumerate((0,7,16,25,31),1)]
    dg=read(root,'dgscreen')
    sh=read(root,'shscreen')
    assert [r['mode'] for r in dg]==list(range(-1,6))
    assert all(r['layers']==40 and r['seed']==3680 for r in dg)
    configs=[(-1,-1)]+[(i,-1) for i in range(14)]+[(-1,j) for j in range(4)]
    configs+=[(i,j) for i in (1,3,7,11) for j in (1,3)]
    assert [(r['t'],r['up'],r['down']) for r in sh]==[(t,*c) for t in (6,5) for c in configs]
    assert all(r['seed']==14923+r['t'] for r in sh)
    for r in dg+sh:
        assert len(r['us'])==32 and min(r['us'])>0 and r['median']==st.median(r['us'])
    print('dual gate us',[(r['mode'],round(r['median'],4)) for r in dg])
    print('shared us',[(r['t'],r['up'],r['down'],round(r['median'],4)) for r in sh if
                       (r['up'],r['down'])==(-1,-1) or (r['up']>=0 and r['down']>=0)])
    def trace(rows,seed,k):
        assert len(rows)==(698 if '+dg' in k else 738)*7
        for name,blocks,mix,num in [('lx_dual_gate',20,40,40),('lx_share_up',18,0,43),('lx_share_down',20,40,43)]:
            ops=[r for r in rows if name in r['Name']]
            assert len(ops)==(num*7 if ('+dg' if name=='lx_dual_gate' else '+sh') in k else 0)
            assert all(r['Block Num']==str(blocks) and r['Mix Block Num']==str(mix) for r in ops)
            print(seed,name,'ms',round(sum(float(r['Duration(us)']) for r in ops)/7000,5))
    compare(root,'sh',keys,lines,trace=trace,packed=keys)


def verify_split(root):
    keys=[RX+s for s in SPLIT]
    lines=(root/'sxchecks.txt').read_text().splitlines()
    def trace(rows,seed,k):
        assert len(rows)==698*7
        assert k in (keys[3]+'+b',keys[5]+'+b')
        a=[r for r in rows if 'lx_share_up' in r['Name']]
        assert len(a)==43*7 and not any('lx_share_down' in r['Name'] for r in rows)
        assert all(r['Block Num']==('18' if 'sh1x' in k else '9') and r['Mix Block Num']=='0' for r in a)
        for name in ('lx_share_up','lx_resident','lx_dual_gate','lx_flat_act'):
            ops=[r for r in rows if name in r['Name']]
            assert len(ops)==(43 if name=='lx_share_up' else 40)*7
            print(seed,name,'ms',round(sum(float(r['Duration(us)']) for r in ops)/7000,5))
    compare(root,'sx',keys,lines,trace=trace,packed=keys)


if __name__=='__main__':
    root=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent
    if len(sys.argv)<3 or sys.argv[2]=='sh':verify(root)
    if len(sys.argv)<3 or sys.argv[2]=='sx':verify_split(root)
