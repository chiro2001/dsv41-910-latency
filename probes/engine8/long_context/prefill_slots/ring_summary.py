"""核对单设备元数据测试覆盖、重复次数和时钟。"""
import csv
from pathlib import Path
from statistics import median
from math import isfinite
import sys

FIELDS='rows cases elements repeat order calls expanded_us fused_us'.split()
HEADER='expanded_us fused_us ratio min_ratio'.split()


def require(ok):
    if not ok:raise ValueError('元数据覆盖或计时不符')


def export(events):
    a,b,z=events
    require(a=={'kind':'exact','cases':64,'elements':64*(2048*2+5)})
    require(b['kind']=='timed' and b['reps']==64 and z=={'kind':'done'})
    t=b['times']
    for j,(x,y) in enumerate(zip(t['base'],t['one'],strict=True)):
        yield dict(zip(FIELDS,(2048,64,a['elements'],j,'AB' if j%2==0 else 'BA',64,x,y),strict=True))


def summarize(rows):
    require(len(rows)==6)
    base=[]
    fused=[]
    for j,r in enumerate(rows):
        require(set(r)==set(FIELDS))
        require(tuple(int(r[k]) for k in FIELDS[:4])==(2048,64,262464,j))
        require(r['order']==('AB' if j%2==0 else 'BA') and int(r['calls'])==64)
        x,y=float(r['expanded_us']),float(r['fused_us'])
        require(all(isfinite(v) and v>0 for v in (x,y)))
        base.append(x)
        fused.append(y)
    a,b=median(base),median(fused)
    return tuple(round(x,6)for x in (a,b,a/b,min(v/w for v,w in zip(base,fused,strict=True))))


if __name__=='__main__':
    with Path(__file__).with_name('ring_pairs.csv').open(encoding='utf-8') as f:
        result=summarize(list(csv.DictReader(f)))
    w=csv.writer(sys.stdout,lineterminator='\n')
    w.writerow(HEADER)
    w.writerow(result)
