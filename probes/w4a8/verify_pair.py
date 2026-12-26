"""Verify TP8 Wo_B and mHC+Q_A/KV trials."""
import statistics as st
import sys
from pathlib import Path
from compare_rank import read,compare
from verify_short import CP

SR=CP+'+sa2+end20+cp9'


def verify(root):
    keys=[SR+s for s in ('','+wb5','+rx11','+wb5+rx11','+wb1+rx11','+wb9+rx10','+wb5+rx10','+wb1+rx19')]
    lines=(root/'rxchecks.txt').read_text().splitlines()
    assert lines[:2]==[f'WoB order checked {t} 320 16 16 20' for t in (6,5)]
    assert lines[2:10]==[f'WoB checked {t} {j} 12 {(j+1)*12*40*t*5120}' for t in (6,5) for j in (0,8,16,31)]
    # mHC outputs, quant, scales, raw projection and dequantized BF16.
    size=(4+1+1)*5120+4+16+4+1+2*1792
    assert lines[10:22]==[f'pair checked {t} {j} 24 {24*40*t*size}' for t in (6,5) for j in (-4,0,8,16,24,31)]
    for tag,count,seed,report in [('wbscreen',12,12514,(-1,1,5,9)),('rxscreen',24,7710,(-1,10,11,19))]:
        rows=read(root,tag)
        assert [(r['t'],r['mode']) for r in rows]==[(t,j) for t in (6,5) for j in range(-1,count)]
        for r in rows:
            assert r['seed']==seed+r['t'] and len(r['us'])==32
            assert min(r['us'])>0 and r['median']==st.median(r['us'])
        print(tag,'us',[(r['t'],r['mode'],round(r['median'],4)) for r in rows if r['mode'] in report])
    def trace(rows,seed,k):
        assert len(rows)==738*7
        a=[r for r in rows if ('lx_pair_qkv' if '+rx' in k else 'lx_roll') in r['Name']]
        b=[r for r in rows if 'lx_wob' in r['Name']]
        assert len(a)==43*7 and len(b)==(43*7 if '+wb' in k else 0)
        assert all(r['Block Num']=='20' and r['Mix Block Num']=='40' for r in a)
        assert all(r['Block Num']=='20' and r['Mix Block Num']=='0' for r in b)
        print(seed,'mHC+Q_A/KV ms',round(sum(float(r['Duration(us)']) for r in a)/7000,5))
    compare(root,'rx',keys,lines,trace=trace,packed=keys)


if __name__=='__main__':
    verify(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent)
