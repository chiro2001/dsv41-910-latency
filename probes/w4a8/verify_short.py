"""Verify dense-prefix attention and Top-K order expert reduction."""
from pathlib import Path
import statistics as st
import sys

from compare_rank import compare,read
from verify_compressed import TD

CP=TD+'+cmp4'


def verify(root):
    keys=[CP+s for s in ('','+sa0','+end20','+sa0+end20','+sa0+end12','+sa0+end17')]
    lines=(root/'sachecks.txt').read_text().splitlines()
    assert lines[:5]==[f'short checked {j} 1 {(j+1)*2*6*8*512}' for j in (0,8,16,32,63)]
    assert lines[5:9]==[f'end checked {j} 24 {(j+1)*24*40*6*5120}' for j in (0,8,16,31)]
    s=read(root,'sascreen')
    assert [(r['ratio'],r['mode']) for r in s]==[(r,k) for r in (2,1) for k in (-1,0)]
    e=read(root,'endscreen')
    assert [r['mode'] for r in e]==list(range(-1,24))
    for r in s+e:
        assert r['seed']==(11249 if 'ratio' in r else 8239)
        assert len(r['us'])==32 and min(r['us'])>0 and r['median']==st.median(r['us'])
    print('attention us',[(r['ratio'],r['mode'],round(r['median'],4)) for r in s])
    print('reduction us',[(r['mode'],round(r['median'],4)) for r in e if r['mode'] in (-1,12,17,20)])
    def trace(rows,seed,key):
        assert len(rows)==776*7
        fast='+sa0' in key
        a=[r for r in rows if 'lx_short' in r['Name']]
        b=[r for r in rows if 'SparseFlashMlaVllm' in r['Name']]
        assert len(a)==(38*7 if fast else 0) and len(a)+len(b)==43*7
        assert all(r['Block Num']=='6' and r['Mix Block Num']=='12' for r in a)
        end=[r for r in rows if 'lx_flat_end' in r['Name']]
        assert len(end)==(40*7 if '+end' in key else 0)
        if end:
            blocks=30 if '+end12' in key else 24
            assert all(int(r['Block Num'])==blocks and r['Mix Block Num']=='0' for r in end)
        print(seed,'attention ms/replay',round(sum(float(r['Duration(us)']) for r in a+b)/7000,5))
    compare(root,'sa',keys,lines,trace=trace,packed=keys)


if __name__=='__main__':
    verify(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent)
