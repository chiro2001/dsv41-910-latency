"""Keep W2 separate. Sweep the local-merge Vector count and publication group size."""
import json
from pathlib import Path
import numpy as np

CONFIGS=((24,4),(24,7),(24,2),(30,4),(30,7),(48,4),(48,7))


def source():
    from column_gen import source as column
    from generate import once
    s=column(8)
    ref=s[s.index('namespace epjoin {'):s.index('extern "C" void column_run')]
    body=s[s.index('extern "C" void column_run'):s.index('    if(mode==0) {')]
    start=s[s.index('    if(mode==0) {'):s.index('    } else if(mode==1)')]
    out=s[:s.index('namespace epjoin {')]
    for batch in sorted({b for _,b in CONFIGS}):
        ns=once(ref,'namespace epjoin {',f'namespace split{batch} {{')
        out+=once(ns,'publish<4>',f'publish<{batch}>')
    out+=body
    for i,(grid,batch) in enumerate(CONFIGS):
        case=once(start,'mode==0',f'mode=={i}')
        case=once(case,'epjoin::',f'split{batch}::')
        out+=once(case,'6,6,4,true><<<24,',f'6,6,{grid//6},true><<<{grid},')+'    }\n'
    return out+'}\n'


def report(folder):
    paths=sorted(folder.glob('rank*.json'))
    if paths!=[folder/f'rank{i}.json' for i in range(8)]:
        raise ValueError('Missing or extra workers')
    rows=[json.loads(p.read_text()) for p in paths]
    first=rows[0]
    if first.get('group')!=8 or any(r!=first for r in rows):
        raise ValueError('Peer mismatch')
    x=np.asarray(first['times'])
    if (x.ndim!=2 or not len(x) or x.shape[1]!=len(CONFIGS) or x.dtype.kind not in 'fiu'
            or not np.isfinite(x).all() or x.min()<=0):
        raise ValueError('Invalid timing matrix')
    pairs=first['pairs']
    if (type(pairs)!=int or pairs<2 or first['calls']!=[4+len(x)*(2*pairs+3)]*len(CONFIGS)
            or first['checked']!=(len(x)+3)*40*6*5120):
        raise ValueError('Incorrect coverage or replay count')
    return dict(configs=CONFIGS,steps=len(x),means=x.mean(0).round(5).tolist(),
                wins=(x<x[:,:1]).sum(0).tolist(),
                delta_us=((x-x[:,:1]).mean(0)*1000).round(2).tolist())


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('folders',type=Path,nargs='+')
    for folder in parser.parse_args().folders:
        print(json.dumps(report(folder)))
