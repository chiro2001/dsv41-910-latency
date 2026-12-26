"""Verify 256 recorded routing steps with two further sets of dummy weights."""
from pathlib import Path
import sys

import numpy as np
from compare_rank import compare
from verify_s4 import samples
from verify_compressed import TD
from verify_short import CP
from verify_pair import SR
from verify_window import KEYS as WIN

KEYS=[TD,CP,CP+'+sa0+end20',SR,WIN[0],WIN[1],WIN[3],WIN[4],WIN[5]]
SEEDS=(3955,4409)


def verify(root):
    lines=(root/'longchecks.txt').read_text().splitlines()
    def trace(rows,seed,k):
        latest=k==KEYS[6]+'+b'
        assert k in (KEYS[6]+'+b',KEYS[0]+'+b')
        assert len(rows)==(693 if latest else 808)*7
        for name,count in [('SparseFlashMla',0 if latest else 43),('lx_short',38 if latest else 0),
                           ('lx_window',5 if latest else 0),('lx_tokdown',40),('lx_resident',40),
                           ('lx_qb8',43),('lx_dual_gate',40 if latest else 0),('lx_roll',43)]:
            ops=[r for r in rows if name in r['Name']]
            assert len(ops)==count*7,(name,len(ops))
            print(seed,name,round(sum(float(r['Duration(us)']) for r in ops)/7000,5),'ms')
    compare(root,'long',KEYS,lines,seeds=SEEDS,trace=trace,count=256,packed=KEYS)
    data=[samples(root,'longrank'+str(s),256,s) for s in SEEDS]
    use=lambda k:np.array([[d[k],d[k+'+b']] for d in data])
    direct=np.array([d['direct'] for d in data])
    for i in (6,7,8):
        x=use(KEYS[i])
        a=x.mean(axis=1)
        print(i,'raw P50/P95/P99/P100',*[round(sorted(x.ravel())[min(x.size-1,int(p*x.size))],6)
                                         for p in (.5,.95,.99,1.)])
        print(i,'vs direct, reduction ms / % / wins',round((direct-a).mean(),6),
              round(100*(1-a.mean()/direct.mean()),4),int((a<direct).sum()))
        for j in (5,6,7,8):
            if i==j:continue
            diff=use(KEYS[j]).mean(axis=1)-a
            print(i,'vs',j,'mean savings',round(diff.mean(),6),'wins by seed',*(diff>0).sum(axis=1))


if __name__=='__main__':
    verify(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent)
