"""Per-frame best-case T6 expert count balance. Dummy sensitivity experiment only."""
import argparse
from pathlib import Path

import numpy as np

from fixed_routes import stats


def balance(ids):
    stats(ids)
    result=np.empty_like(ids,dtype=np.int32)
    for layer,x in enumerate(ids):
        unique,rows=np.unique(x,return_counts=True)
        capacity=[set(range(48)) for _ in range(8)]
        loads=[0]*8
        mapping={}
        for count,e in sorted(zip(rows,unique),key=lambda pair:(-int(pair[0]),int(pair[1]))):
            # One bin per distinct expert, including all duplicate tokens.
            owner=min(range(8),key=lambda r:(-len(capacity[r]),loads[r],(r-layer)%8))
            slot=int(e)%48
            if slot not in capacity[owner]:
                slot=min(capacity[owner])
            capacity[owner].remove(slot)
            loads[owner]+=int(count)
            mapping[int(e)]=owner*48+slot
        if len(set(mapping.values()))!=len(unique):
            raise ValueError('Merged two expert identities')
        result[layer]=np.array([mapping[int(e)] for e in x.ravel()]).reshape(x.shape)
    if not np.array_equal(stats(result).max(1),(stats(ids).sum(1)+7)//8):
        raise ValueError('Unbalanced workload')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('out',type=Path)
    a=p.parse_args()
    ids=np.load(a.source,allow_pickle=False)
    m=balance(ids)
    with a.out.open('xb') as f:
        np.save(f,m,allow_pickle=False)
    for x in (ids,m):
        s=stats(x)
        print('Total',s.sum(),'peak sum',s.max(1).sum(),'per rank',s.sum(0).tolist())
