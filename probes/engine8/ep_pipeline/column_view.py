"""Convert the diagnostic W2 data into relative clocks only, without worker metadata."""
from pathlib import Path
import argparse
import json
import numpy as np

from column_report import summarize


def relative(x):
    # Input [step, mode (except separate), layer, block, mark].
    first=x[...,0].min(-1,keepdims=True)[...,None]
    return np.where(x,x-first+1,0)[...,:9]


def select(data, index):
    """One actual median-duration observation per rank and layer. No timebase across ranks."""
    if data.ndim!=6 or data.shape[0]!=8 or data.shape[-3:]!=(40,60,9) or data.shape[1]%2!=1:
        raise ValueError('Expected an odd step count on eight ranks')
    x=data[:,:,index].astype(np.int64)
    c=x[...,:20,:4]-1
    v=x[...,20:44 if index in (0,5) else 60,:]-1
    marks=[0,1,4,2,3,5,6,7,8] if index==3 else [0,1,2,3,5,6,7,8]
    v=v[...,marks]
    if (c.min()<0 or v.min()<0 or np.any(np.diff(c,axis=-1)<0) or np.any(np.diff(v,axis=-1)<0)
            or np.any(np.minimum(c[...,0].min(-1),v[...,0].min(-1))!=0)):
        raise ValueError('Inconsistent clocks')
    end=np.maximum(c[...,-1].max(-1),v[...,-1].max(-1))
    step=np.argsort(end,axis=1,kind='stable')[:,end.shape[1]//2]
    ids=(np.arange(8)[:,None],step,np.arange(40)[None,:])
    # Lane-local wait and first publication marks. In prefix, the first
    # notification and first merge share a single interval.
    lead=c[...,-1].max(-1)-v[...,-3].min(-1)
    return dict(step=step.tolist(), cube=c[ids].tolist(), vec=v[ids].tolist(),
                entered=int((c[...,-1].max(-1)>v[...,-4].min(-1)).sum()),
                samples=end.size, before=int((lead>0).sum()), margin=int(np.median(lead)),
                tail=int(np.median(v[...,-3].max(-1)-c[...,-1].max(-1))),
                skew=int(np.median(np.ptp(c[...,-1],axis=-1))))


def compact(data, report):
    n=len(report['means'])
    if (report['peers']!=8 or data.shape[1:3]!=(report['steps'],n-1) or n not in (3,5,7)
            or data.dtype.kind not in 'ui'):
        raise ValueError('Timing and diagnostic groups differ')
    return dict(ms=[float(x) for x in report['means']], wins=[int(x) for x in report['wins']],
                steps=int(report['steps']), checked=int(report['checked']),
                events=[select(data,i) for i in range(n-1)])


def render(short,long):
    template=Path(__file__).with_name('column.template.html').read_text()
    data=json.dumps([short,long],allow_nan=False,separators=(',',':'))
    if any(c in data for c in '<>&'):
        raise ValueError('Unsafe data')
    return template.replace('/*DATA*/',data)


def load(root):
    report=summarize(root)
    data=np.stack([relative(np.load(root/f'log{i}.npy',allow_pickle=False)[:,1:]) for i in range(8)])
    return compact(data,report)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('short',type=Path)
    cli.add_argument('long',type=Path)
    cli.add_argument('output',type=Path)
    args=cli.parse_args()
    args.output.write_text(render(load(args.short),load(args.long)))
