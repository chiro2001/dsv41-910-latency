"""Count observed active experts and matrix bytes, independent of profiler."""
import argparse,json
from pathlib import Path
import statistics as st


def samples(path):
    with path.open() as f:
        header=json.loads(next(f))
        if 'routeaudit' not in header['env']['LX_PATCH']:
            raise ValueError('expected direct device routing capture')
        for line in f:
            req=json.loads(line)
            if req['summary']['run']<0:continue
            out=dict(prompt=req['summary']['prompt'],tp=header['args']['tp'])
            for tag,layers in req['details'][0]['routing'].items():
                assert len(layers)==(40 if tag=='target' else 3)
                means=[m['unique'] for m in layers]
                assert len(set(m['recorded'] for m in layers))==1
                out[tag]=dict(experts=layers[0]['e'],mean=st.mean(means),median_layer=st.median(means),
                              low=min(m['min_unique'] for m in layers),high=max(m['max_unique'] for m in layers),
                              layers=len(layers),steps=layers[0]['recorded'],
                              busiest_rank_extra_pairs=st.mean(m['pair_skew_mean'] for m in layers),
                              ever_touched=st.mean(m['active_over_window'] for m in layers))
            out['routed_w4_gb_per_rank']=sum(out[m]['layers']*out[m]['mean'] for m in ['target','draft'])*5120*2304*3/2/1e9/out['tp']
            yield out


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('files',type=Path,nargs='+')
    a=p.parse_args()
    for file in a.files:
        for stats in samples(file):print(json.dumps(stats))
