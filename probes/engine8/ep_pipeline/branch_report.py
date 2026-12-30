"""Reconcile independent stream markers on a single rank, then compare rank-local durations."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from edge_report import load, PAIRS
from route_report import measure, windows


def batch(root, rec):
    route, edge = load(root, rec, 24)
    start, end, digest = rec['hooks']['branch_clock']
    if [start,end] != rec['hooks']['clock73'][:2]:
        raise ValueError('Inconsistent branch interval')
    blob = (root/f"branch_{rec['rank']}_{start}_{end}.bin").read_bytes()
    if hashlib.sha256(blob).hexdigest() != digest:
        raise ValueError('Branch clock digest mismatch')
    branch = np.frombuffer(blob,dtype='<i8').reshape(40,end-start,72,5)
    if not np.all(branch[..., 0] == np.arange(start+1,end+1)[None,:,None]):
        raise ValueError('Invalid branch generation')
    if (np.any(branch[..., 1]<=0) or np.any(branch[..., 1]>branch[..., 4])
            or np.any(np.diff(branch[..., :60, 1:], axis=-1)<0)):
        raise ValueError('Invalid branch clock')
    return route, edge, branch[:,3:-3]


def samples(root):
    groups = {}
    for line in (root/'requests.jsonl').read_text().splitlines():
        row = json.loads(line)
        ranks = sorted(row['details'],key=lambda r:r['rank'])
        if ([r['rank'] for r in ranks] != list(range(8)) or
                len({tuple(r['hooks']['clock73'][:2]) for r in ranks}) != 1):
            raise ValueError('Rank or epoch mismatch')
        arrays = zip(*(batch(root,r) for r in ranks),strict=True)
        groups.setdefault(row['prompt'],[]).append(tuple(np.stack(a) for a in arrays))
    for length, runs in groups.items():
        yield length, tuple(np.concatenate(items,axis=2) for items in zip(*runs,strict=True))


def summarize(route, edge, branch):
    _, seg = measure(route)
    r0, r1 = windows(route)
    g0, g1 = windows(branch[..., :60, :])
    u0, u1 = windows(branch[..., 60:66, :])
    d0, d1 = windows(branch[..., 66:, :])
    m0, m1 = edge[..., :24, 1].min(-1), edge[..., :24, 14].max(-1)
    finish = np.maximum(d1,r1)
    start = np.minimum(r0,u0)
    if any(np.any(a>b) for a,b in [(g1,start),(u1,d0),(finish,m0),(m0,m1),
                                   (m1[:,:-1],g0[:,1:])]):
        raise ValueError('Impossible cross-stream order')
    overlap = np.maximum(0,np.minimum(r1,d1)-np.maximum(r0,u0))
    s = dict(gate=g1-g0, to_route=r0-g1, to_shared=u0-g1, upper=u1-u0, swiglu_interval=d0-u1,
             lower=d1-d0, shared=d1-u0, route=seg['total'], up=seg['up'], pack=seg['pack'],
             down=seg['down'], gap1=seg['gap1'], gap2=seg['gap2'], route_gaps=seg['gap1']+seg['gap2'], overlap=overlap,
             shared_late=np.maximum(0,d1-r1), post_join=m0-finish, merge=m1-m0, ffn=m1-g0)
    if not np.array_equal(s['ffn'], sum(s[k] for k in
                          ('gate','to_route','route','shared_late','post_join','merge'))):
        raise ValueError('Duration accounting error')
    out = dict(samples=int(np.prod(r0.shape[1:])))
    for name, rank in [('long',seg['total'].argmax(0)),('short',seg['total'].argmin(0))]:
        def pick(x):
            return np.take_along_axis(x,rank[None],axis=0)[0]
        stats = {k:round(float(pick(v).mean()),2) for k,v in s.items()}
        stats['shared_late_count'] = int(np.count_nonzero(pick(s['shared_late'])))
        stats['shared_ends_before_w2'] = int(np.count_nonzero(pick(d1)<=pick(r1-seg['down'])))
        # Estimate the observed headroom within W2, without assuming any
        # particular order in which its output blocks reach memory.
        headroom = pick(r1-d1)
        stats['end_margin_q10_q50_q90'] = [round(float(np.percentile(headroom,v)),2) for v in (10,50,90)]
        stats['ready_by_mid_w2'] = int(np.count_nonzero(2*headroom >= pick(seg['down'])))
        stats['ready_by_3q_w2'] = int(np.count_nonzero(4*headroom >= pick(seg['down'])))
        stats['shared_overlap_fraction'] = round(float(pick(overlap).sum()/pick(s['shared']).sum()),5)
        for key,p in [('reuse',PAIRS), ('other',np.setdiff1d(np.arange(39),PAIRS))]:
            # Keep the producer's rank for the complete interval.
            def select(x):
                return np.take_along_axis(x,rank[None,p],axis=0)[0]
            total = g0[:,p+1]-g0[:,p]
            pieces = dict(ffn=s['ffn'][:,p])
            if key=='reuse':
                z = edge[:,p]
                j0,j1 = z[...,24:,1].min(-1),z[...,24:,14].max(-1)
                pieces.update(to_join=j0-m1[:,p],join=j1-j0,remainder=g0[:,p+1]-j1)
            else:
                pieces.update(remainder=g0[:,p+1]-m1[:,p])
            if not np.array_equal(total,sum(pieces.values())) or min(v.min() for v in pieces.values())<0:
                raise ValueError('Inconsistent adjacent layers')
            stats[key] = {k:round(float(select(v).mean()),2) for k,v in dict(pieces,total=total).items()}
        out[name]=stats
    return out


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    args=parser.parse_args()
    print(json.dumps({k:summarize(*v) for k,v in samples(args.folder)},indent=2))
