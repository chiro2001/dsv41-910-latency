"""Compare repeated captures and the two slot policies with the grouped wr22 control."""
import sys
from pathlib import Path

import numpy as np

from verify_p01 import load


def report(data):
    wr = data['nz','wr22']
    direct = data['nz','direct']
    print('NZ mode, mean, p95, ms saved vs wr22, wins vs wr22, ms saved vs direct')
    for (layout, mode), x in data.items():
        if layout == 'nz':
            print(mode, *(round(y,5) for y in (x.mean(), sorted(x)[91], (wr-x).mean())),
                  int((x<wr).sum()), round((direct-x).mean(),5))


if __name__ == '__main__':
    d = Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent
    a = load(d,'slots1',831)
    b = load(d,'slots2',2479)
    assert len(a)==14 and len(b)==16
    report(a)
    report(b)
    ref = np.concatenate([r['nz','wr22'] for r in (a,b)])
    for mode in ('direct','wr22','slot02','slot12','slot22'):
        x = np.concatenate([r['nz',mode] for r in (a,b)])
        print('first captures',mode,'mean, p95, wins vs wr22', round(x.mean(),6),
              sorted(x)[182],int((x<ref).sum()))
    checks = (d / 'slotchecks.txt').read_text().splitlines()
    all_outputs, = (s for s in checks if s.startswith('all outputs '))
    words = all_outputs.split()
    assert list(map(int,words[2:5])) == [96,43,96*(40*6+3*5)*5120]
    assert set(words[5:]) == {'wr22','slot02','slot12','slot22','slot00','slot02_b','slot12_b','slot22_b'}
    print(all_outputs)
    for x,y in [('wr22','slot00'), ('slot02','slot02_b'), ('slot12','slot12_b'), ('slot22','slot22_b')]:
        print(x, 'repeat gap, ms', round(np.mean(b['nz',y]-b['nz',x]),5))
