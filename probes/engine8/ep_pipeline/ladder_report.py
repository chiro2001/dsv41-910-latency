"""Check paired split-launch W2 replays and summarize both workload families."""
import argparse
import json
from pathlib import Path
import numpy as np


def report(path):
    files=sorted(path.glob('rank*.json'))
    if not files or len(files) not in (1,2,4,8) or files!=[path/f'rank{i}.json' for i in range(len(files))]:
        raise ValueError('Incomplete ranks')
    rows=[json.loads(p.read_text()) for p in files]
    row=rows[0]
    if row['group']!=len(rows) or any(v!=row for v in rows):
        raise ValueError('Inconsistent rank output')
    if row.get('ladder')!='local-batch4-batch7' or len(row.get('routes',''))!=64:
        raise ValueError('Missing ladder metadata')
    x=np.asarray(row['times'])
    if (x.ndim!=2 or x.shape[1]!=3 or len(x)%2 or not len(x)
            or x.dtype.kind not in 'fiu' or not np.isfinite(x).all() or x.min()<=0):
        raise ValueError('Invalid timing matrix')
    k=row['pairs']
    if (type(k)!=int or k<2 or row['calls']!=[4+len(x)*(3+2*k)]*3
            or row['checked']!=(len(x)+3)*40*6*5120):
        raise ValueError('Incomplete checks')
    stats=dict(peers=len(rows),routes=row["routes"],steps=len(x)//2,pairs=k)
    for key,y in [('uniform',x[::2]),('bucket',x[1::2])]:
        stats[key]=dict(mean_ms=y.mean(0).round(5).tolist(),
                        p95_ms=np.percentile(y,95,axis=0).round(5).tolist(),
                        overhead_us=((y[:,1:]-y[:,0:1]).mean(0)*1000).round(2).tolist(),
                        wins=int((y[:,2]<y[:,1]).sum()))
    return stats


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folders',type=Path,nargs='+')
    for f in p.parse_args().folders:
        print(json.dumps(report(f)))
