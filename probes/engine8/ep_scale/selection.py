"""Select archived L128 target routes by per-layer active-expert imbalance."""
from pathlib import Path
from statistics import mean, median
from math import ceil


def excess(rows,n):
    total=0.
    for row in rows:
        loads=[0]*n
        for eid in set(row):
            if eid//48<n:
                loads[eid//48]+=1
        total+=max(loads)-mean(loads)
    return total


def select(samples,n):
    if not len(samples) or n not in (1,2,4,8):
        raise ValueError('Expected at least one route and 1, 2, 4 or 8 owners')
    values=[excess(rows,n) for rows in samples]
    order=sorted((v,i) for i,v in enumerate(values))
    return dict(world=n,count=len(values),first=values[0],first_rank=order.index((values[0],0))+1,
                median=median(values),sample_p50=order[ceil(.50*len(order))-1],
                sample_p95=order[ceil(.95*len(order))-1])


if __name__=='__main__':
    import numpy as np
    with np.load(Path(__file__).resolve().parents[2]/'w4a8/routes.npz',allow_pickle=False) as data:
        target=data['target128'].tolist()
    for n in (1,2,4,8):
        print(select(target,n))
