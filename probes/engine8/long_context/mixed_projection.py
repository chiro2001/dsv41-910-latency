"""按八类自然负载分别求八轮中位数，再汇总。保留逐组配对。"""
import csv
from collections import defaultdict
from math import isfinite
from pathlib import Path
from statistics import median

COSTS=('eager_us','graph_us','load_eager_us','load_graph_us')


def require(ok):
    if not ok:raise ValueError('轮次、分组、计数或时长异常')


def summary(rows):
    timing=defaultdict(list)
    layout={}
    for r in rows:
        i,k,unique,active,empty=(int(r[h])for h in ('group','round','unique','active','empty'))
        require(1<=i<=8 and k==1+len(timing[i])<=8 and 0<=empty<16 and
                2<=unique<=16-empty<=active<=48*(16-empty))
        require(layout.setdefault(i,(active,unique,empty))==(active,unique,empty))
        cost=[float(r[h]) for h in COSTS]
        require(all(isfinite(x) and x>0 for x in cost))
        timing[i].append(cost)
    require(set(timing)==set(range(1,9)) and all(len(xs)==8 for xs in timing.values()))
    active=[layout[i][0] for i in range(1,9)]
    require(sum(active)==16*7*6 and active==sorted(active))
    arms=[list(map(median,zip(*timing[i]))) for i in range(1,9)]
    for j in (0,2):
        native=[a[j] for a in arms]
        graph=[a[j+1] for a in arms]
        yield (round(median(native),3),round(median(graph),3),
               round(median(g/e for g,e in zip(graph,native)),5),sum(g<e for g,e in zip(graph,native)))


if __name__=='__main__':
    with Path(__file__).with_suffix('.csv').open(encoding='utf-8') as f:
        for name,values in zip(('固定输入','动态刷新'),summary(csv.DictReader(f)),strict=True):
            print(name,*values)
