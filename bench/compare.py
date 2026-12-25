"""Compare two first-verification-step traces captured by the teacher extension."""
import argparse
import json
import numpy as np
from pathlib import Path


def compare(a,b):
    stats={}
    with np.load(a,allow_pickle=False) as ra,np.load(b,allow_pickle=False) as rb:
        assert set(ra)==set(rb)
        for k in ('ids','pos','draft_ids','draft_pos'):
            if not np.array_equal(ra[k],rb[k]):raise AssertionError((k,ra[k],rb[k]))
        for k in sorted(ra.files):
            if k in ('ids','pos','draft_ids','draft_pos'):continue
            u=ra[k].astype(np.float64).ravel()
            v=rb[k].astype(np.float64).ravel()
            if not np.isfinite(u).all() or not np.isfinite(v).all():raise ValueError(k)
            ref=np.linalg.norm(u)
            diff=np.linalg.norm(v-u)
            cos=np.dot(u,v)/max(ref*np.linalg.norm(v),1e-30)
            stats[k]=dict(cos=float(cos),rel_l2=float(diff/max(ref,1e-30)),
                          max_abs=float(np.abs(v-u).max()),equal=float((u==v).mean()))
            if k=='logits':
                u=ra[k].astype(np.float64)
                v=rb[k].astype(np.float64)
                def probs(x):
                    e=np.exp(x-x.max(-1,keepdims=True))
                    return e/e.sum(-1,keepdims=True)
                stats[k]['tv_max']=float(0.5*np.max(np.abs(probs(u)-probs(v)).sum(-1)))
                stats[k]['top1']=float((u.argmax(-1)==v.argmax(-1)).mean())
    return stats


def main():
    p=argparse.ArgumentParser()
    p.add_argument('reference',type=Path)
    p.add_argument('test',type=Path)
    p.add_argument('-o',type=Path)
    a=p.parse_args()
    all_stats={}
    for file in sorted(a.test.glob('*.npz')):
        stats=compare(a.reference/file.name,file)
        all_stats[file.name]=stats
        print(file.name,len(stats),'checks',sum(x['equal']==1 for x in stats.values()),'identical')
        for k in ('r00','r01','r10','r20','r39','hidden','logits','d_r02','draft_out'):
            if k in stats:print(k,{key:round(v,8) for key,v in stats[k].items()})
    assert all_stats
    if a.o:a.o.write_text(json.dumps(all_stats,indent=2))
if __name__=='__main__':main()
