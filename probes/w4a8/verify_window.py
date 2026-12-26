"""Check main/draft SWA semantics, launch geometry and paired TP8 measurements."""
import statistics as st
import sys
from pathlib import Path

import numpy as np
from compare_rank import read,compare,SEEDS
from verify_s4 import samples
from verify_shared import RX


MODES=('','+dg4','+dg4+win0','+dg4+win2','+dg4+sh11x-1+win2','+dg4+dh3x1+win2','+win2','+dg1+win2')
KEYS=[RX+s for s in MODES]


def verify(root):
    lines=(root/'winchecks.txt').read_text().splitlines()
    assert lines[:12]==[f'window checked {t} {j} {(j+1)*2*t*8*512}' for t in (6,5) for j in (0,7,16,32,63,95)]
    rows=read(root,'winscreen')
    assert [(r['t'],r['mode']) for r in rows]==[(t,j) for t in (6,5) for j in (-1,0,2)]
    for r in rows:
        assert r['seed']==19615+r['t'] and len(r['us'])==32
        assert min(r['us'])>0 and r['median']==st.median(r['us'])
        print('window us',r['t'],r['mode'],round(r['median'],4))
    def trace(rows,seed,k):
        fast='+win2' in k
        assert len(rows)==(693 if fast else 698)*7
        stock=[r for r in rows if 'SparseFlashMla' in r['Name']]
        assert len(stock)==(0 if fast else 5*7)
        short=[r for r in rows if 'lx_short' in r['Name']]
        assert len(short)==38*7
        window=[r for r in rows if 'lx_window' in r['Name']]
        assert len(window)==(5*7 if fast else 0)
        for t,layers in ((5,3),(6,2)):
            z=[r for r in window if r['Block Num']==str(t) and r['Mix Block Num']==str(t*2)]
            assert len(z)==(layers*7 if fast else 0)
        print(seed,'five SWA ops ms',round(sum(float(r['Duration(us)']) for r in stock+window)/7000,5))
    compare(root,'win',KEYS,lines,trace=trace,packed=KEYS)
    for seed in SEEDS:
        d=samples(root,'winrank'+str(seed),96,seed)
        def paired(k):return np.mean([d[k],d[k+'+b']],axis=0)
        diff=paired(KEYS[1])-paired(KEYS[3])
        print(seed,'+dg4 with window mode 2, difference ms',round(diff.mean(),5),'wins',int((diff>0).sum()))


if __name__=='__main__':
    verify(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent)
