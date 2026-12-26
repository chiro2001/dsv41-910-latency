"""Check the EP8 owner load, 43-layer paired graphs and two device timelines."""
import csv
from pathlib import Path
import sys

from verify_nzrank import A, compare
from verify_s4 import read

KEYS = ['ep0+qb9','ep1+qb9','ep2+qb9','ep0+qb9+wb5','ep2+qb9+wb5','ep0+'+A,'ep2+'+A]


def trace(root, prefix, seed, mode):
    with (root/f'{prefix}kernels{seed}.csv').open() as f:
        data=list(csv.DictReader(f))
    assert data and len(data)%7==0
    fast=mode.startswith('ep2+')
    print('timeline',seed,mode,len(data)//7,'tasks')
    for name, count in [('lx_roll',43),('lx_qb8',43),('SparseFlashMla',0 if fast else 43),
                        ('lx_short',38 if fast else 0),('lx_window',5 if fast else 0),
                        ('lx_ep8_dispatch',43 if fast else 0),('lx_ep8_gemm',86 if fast else 0),
                        ('lx_ep8_merge',43 if fast else 0),('lx_ep8_sum',43 if fast else 0),
                        ('aclnnGroupedMatmulSwigluQuantWeightNzV2_',0 if fast else 43),
                        ('aclnnGroupedMatmulWeightNz_',0 if fast else 43)]:
        group=[r for r in data if name in r['Name']]
        assert len(group)==count*7, (name,len(group))
        print(' ',name,count,round(sum(float(row['Duration(us)']) for row in group)/7000,6),'ms')


def verify(root):
    seeds=(9046,7341)
    lines=(root/'erchecks.txt').read_text().splitlines()
    assert lines.count('dispatch checks passed 8') == 2
    for name, d, s in [('target128',7.271354166666667,7.65625),
                       ('draft128',2.3472222222222223,5.086805555555555)]:
        assert lines.count(f'owner {name} 8 {d} {s}') == 2
    for seed in seeds:
        assert all(row['ep']==8 for row in read(root,'errank'+str(seed)))
    compare(root,'er',seeds,KEYS,[(0,1),(1,2),(0,2),(0,3),(3,4),(2,4),(5,6),(4,6)],timeline=trace)


if __name__=='__main__':
    verify(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent)
