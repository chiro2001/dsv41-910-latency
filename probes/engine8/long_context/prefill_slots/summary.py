"""核对单设备缓存槽的逐组计时和边界测试覆盖。"""
import csv
from math import isfinite
from pathlib import Path
from statistics import median
import sys

HEADER='block compressed tile cases elements repeat order iterations baseline_us fused_us'.split()
STATS='block compressed tile baseline_us fused_us ratio min_ratio'.split()
PLAN=[(s,c,w)for s,c in ((64,0),(64,1),(128,0)) for w in (256,128,512)]


def check(ok):
    if not ok:raise ValueError('形状、边界覆盖或成对耗时错误')


def export(records):
    check(len(records)==19 and records[-1]=={'kind':'done'})
    for i,(s,c,w) in enumerate(PLAN):
        a,b=records[2*i:2*i+2]
        key=dict(size=s,pair=bool(c),width=w)
        check(a==dict(kind='exact',**key,cases=4,elements=24576))
        check(b==dict(kind='timed',**key,reps=40,times=b['times']))
        for j,(x,y) in enumerate(zip(b['times']['base'],b['times']['one'],strict=True)):
            yield dict(zip(HEADER,(s,c,w,4,24576,j,'AB' if j%2==0 else 'BA',40,x,y),strict=True))


def aggregate(records):
    check(len(records)==6*len(PLAN))
    for group,key in enumerate(PLAN):
        base=[]
        fused=[]
        for j,r in enumerate(records[group*6:group*6+6]):
            check(set(r)==set(HEADER))
            check(tuple(int(r[k]) for k in HEADER[:6])==(*key,4,24576,j))
            check(r['order']==('AB' if j%2==0 else 'BA') and int(r['iterations'])==40)
            a,b=float(r['baseline_us']),float(r['fused_us'])
            check(all(isfinite(v)and v>0 for v in (a,b)))
            base.append(a)
            fused.append(b)
        result=(median(base),median(fused),median(base)/median(fused),
                min(a/b for a,b in zip(base,fused,strict=True)))
        yield (*key,*(round(x,5)for x in result))


if __name__=='__main__':
    with Path(__file__).with_name('pairs.csv').open(encoding='utf-8')as f:
        rows=list(aggregate(list(csv.DictReader(f))))
    w=csv.writer(sys.stdout,lineterminator='\n')
    w.writerow(STATS)
    w.writerows(rows)
