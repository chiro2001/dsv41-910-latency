"""Out-of-seed expert placement screening. Counts only; no latency prediction."""
import argparse
import json
from pathlib import Path

import numpy as np
from fixed_routes import stats


def rows(frames):
    if frames.ndim!=4 or len(frames)<2:
        raise ValueError('Multiple frames required')
    for frame in frames:
        stats(frame)
    out=np.zeros((len(frames),40,384),np.int16)
    np.add.at(out,(np.arange(len(frames))[:,None,None],
                   np.arange(40)[None,:,None],frames.reshape(len(frames),40,36)),1)
    return out


def placement(train):
    """Pack experts that rarely appear together onto a common owner."""
    mapping=np.empty((40,384),np.int32)
    for layer in range(40):
        x=train[:,layer,:]
        present=(x>0).astype(np.int32)
        active=np.zeros((len(train),8),np.int32)
        load=np.zeros_like(active)
        used=np.zeros(8,np.int32)
        for expert in np.argsort(-present.sum(0),kind='stable'):
            # Minimize the incremental second moment per step, then repeated rows.
            score=present[:,expert]@active
            count=x[:,expert]@load
            owner=int(np.lexsort((np.arange(8),used,count,score,used>=48))[0])
            mapping[layer,expert]=48*owner+used[owner]
            used[owner]+=1
            active[:,owner]+=present[:,expert]
            load[:,owner]+=x[:,expert]
    return mapping


def evaluate(x,assignment):
    if assignment.shape!=(40,384) or assignment.dtype.kind not in 'iu' or not np.all(np.sort(assignment)==np.arange(384)):
        raise ValueError('Expected 48 experts per rank in every layer')
    y=np.take_along_axis(x,np.argsort(assignment)[None,:,:],axis=2).reshape(len(x),40,8,48)
    unique=(y>0).sum(-1)
    peak=unique.max(-1).sum(-1)
    return dict(peak=float(peak.mean()),p95=int(np.quantile(peak,.95,method='higher')),
                peak_rows=float(y.sum(-1).max(-1).sum(-1).mean()),
                ideal=float(((unique.sum(-1)+7)//8).sum(-1).mean()))


def compare(train,test):
    base=np.tile(np.arange(384),(40,1))
    striped=(base%8)*48+base//8
    learned=placement(train)
    return {name:evaluate(test,m) for name,m in
            [('contiguous',base),('striped',striped),('trained',learned)]}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('files',nargs=4,type=Path,help='seed A short and long, then seed B short and long')
    args=p.parse_args()
    x=[rows(np.load(f,allow_pickle=False)) for f in args.files]
    for i in range(4):
        train=np.concatenate(x[2:] if i<2 else x[:2])
        print(json.dumps(dict(test=i,steps=len(x[i]),scores=compare(train,x[i]))))
