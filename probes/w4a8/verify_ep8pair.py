"""Verify paired EP8 routing and two-way reductions, including rank-max intervals."""
from pathlib import Path
import sys

import numpy as np
from verify_ep8rank import KEYS
from verify_nzrank import compare
from verify_s4 import read


def verify(root):
    seeds = (9046,7341)
    lines = (root/'pe8checks.txt').read_text().splitlines()
    assert lines.count('dispatch checks passed 8') == 4
    for name, d, s in [('target128',7.271354166666667,7.65625),
                       ('draft128',2.3472222222222223,5.086805555555555)]:
        assert lines.count(f'owner {name} 8 {d} {s}') == 4
    for seed, owner in zip(seeds, (4,6)):
        for row in read(root, 'pe8rank'+str(seed)):
            assert row['ep']==8 and row['owners']==[owner,owner+1] and row['allreduces']==86
            raw=np.array(row['pair_ms'])
            assert raw.shape==(2,96) and np.all(raw>0)
            assert np.array_equal(raw.max(axis=0),row['ms'])
        start=lines.index('pe8rank'+str(seed))
        end=lines.index('pe8rank7341') if seed==9046 else len(lines)
        middle=lines.index('rank 1',start,end)
        for i, segment in enumerate((lines[start+1:middle],lines[middle:end])):
            assert segment[0]=='rank '+str(i)
            for check in (0,48,95):
                assert f'two EP8 ranks agree {owner+i} {check}' in segment
            assert 'all outputs 96 43 125337600 '+' '.join(KEYS) in segment
    compare(root,'pe8',seeds,KEYS,[(0,1),(1,2),(0,2),(0,3),(3,4),(2,4),(5,6),(4,6)],timeline=None)


if __name__=='__main__':
    verify(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent)
