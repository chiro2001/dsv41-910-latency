"""Summarize NPU kernel_time CSV for BS1 T=6 DSpark.
The first cycle contains a prefill. Use same-anchor distances across full cycles.
Per-kernel durations can overlap and are not a wall-time decomposition.
"""
from collections import defaultdict,Counter
import argparse,csv,re,statistics
from decimal import Decimal


def shorten(op):
    if op.startswith('aclnn'):op=op[5:].split('_')[0]
    return op.strip('_').replace('_kernel','')


def cycles(path,anchor='TransposeBatchMatMul',reps=43):
    with open(path) as f:
        data=list(csv.DictReader(f))
    rows=[]
    base=Decimal(data[0]['Start Time(us)'])
    for r in data:
        rows.append((float(Decimal(r['Start Time(us)'])-base),shorten(r['Name']),float(r['Duration(us)'])))
    rows.sort()
    starts=[i for i,r in enumerate(rows) if r[1]==anchor][::reps]
    assert len(starts)>2, (path,anchor,starts,Counter(r[1] for r in rows).most_common(12))
    return [(rows[t][0]-rows[s][0], rows[s:t]) for s,t in zip(starts[1:],starts[2:])]


def summarize(cs):
    print('cycles',len(cs),'mean_us',round(statistics.mean(d for d,r in cs),2),
          'kernels',round(statistics.mean(len(r) for d,r in cs),1))
    wall=sum(d for d,r in cs)
    ops=defaultdict(list)
    busy=0
    for d,rows in cs:
        end=rows[0][0]
        for t,k,x in rows:
            ops[k].append(x)
            busy+=max(0,t+x-max(t,end))
            end=max(end,t+x)
    print(f'busy (non-overlapping union) {100*busy/wall:.2f}%')
    print(f'{"Avg n":>5} {"mean_us":>8} {"mdn_us":>8} {"sum_us":>8} {"wall%":>6}  name')
    for k,xs in sorted(ops.items(),key=lambda v:-sum(v[1])):
        print(f'{len(xs)/len(cs):5.1f} {statistics.mean(xs):8.2f} {statistics.median(xs):8.2f} {sum(xs)/len(cs):8.1f} {100*sum(xs)/wall:6.2f}  {k}')


def show(cs,index,lo,hi):
    d,rows=cs[index]
    prev=rows[0][0]
    for i,(t,k,x) in enumerate(rows):
        if lo<=i<hi:
            print(f'{i:5d} {t-rows[0][0]:9.2f} {x:7.2f} {t-prev:7.2f}  {k}')
        prev=max(prev,t+x)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('path')
    p.add_argument('--anchor',default='TransposeBatchMatMul')
    p.add_argument('--reps',type=int,default=43)
    p.add_argument('--show',type=int,nargs=3)
    a=p.parse_args()
    cs=cycles(a.path,a.anchor,a.reps)
    if a.show:show(cs,*a.show)
    else:summarize(cs)
