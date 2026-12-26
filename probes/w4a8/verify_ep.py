"""Recompute the busiest-owner workload and all paired EP timings on CPU."""
from pathlib import Path
import sys

import numpy as np

from ep_rank import busiest
from verify_p01 import compare, load


def workload(ep):
    w4 = 0
    with np.load(Path(__file__).with_name('routes.npz')) as trace:
        for tag, experts in [('target128',384),('draft128',128)]:
            raw = trace[tag][:96]
            local, distinct, slots = busiest(raw, experts, ep)
            cap = experts // ep
            for ids, hits, m, expected in zip(raw.reshape(-1,raw.shape[-1]),distinct.flat,
                                              slots.flat,local.reshape(-1,local.shape[-1])):
                count = np.bincount(ids, minlength=experts).reshape(ep,cap)
                best = max((np.count_nonzero(row),row.sum(),-i) for i,row in enumerate(count))
                assert best[:2] == (hits,m)
                assert np.array_equal(expected,np.where(ids//cap==-best[-1],ids%cap,cap))
            print(ep, tag, 'distinct, slots', round(distinct.mean(),4),round(slots.mean(),4))
            w4 += distinct.sum(1).mean()*5120*(2304*ep//8)*1.5
    print(ep, 'logical W4 GB', round(w4/1e9,4))


if __name__ == '__main__':
    root = Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent
    for ep, name in [(4, 'epfour'),(8,'epeight')]:
        workload(ep)
        a,b = (load(root,name+str(i),seed,ep) for i,seed in [(1,831),(2,2479)])
        assert a.keys()==b.keys() and len(a)==8
        compare(a,b,a)
