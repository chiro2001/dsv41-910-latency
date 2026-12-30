"""Attribute the longest local pre-reduce gaps in an existing EP8 target trace."""
import argparse
from collections import Counter, defaultdict
import json
from math import isclose
from pathlib import Path
from statistics import mean

from operators import read_csv, windows
from rank_trace import intervals, validate
from stages910 import reduction_spans
from weights import require


def unpack(cycles):
    """Index W1/W2 inside each local FFN gap; skip the first cycle like rank_trace."""
    samples = intervals(cycles)
    for (gaps, reductions), (_, rows) in zip(samples, cycles[1:]):
        edges = reduction_spans(rows)
        for j in range(1,80,2):
            left,t,d = edges[j-1]
            right,end,_ = edges[j]
            block = rows[left+1:right]
            def unique(prefix):
                matches = [(s,x) for s,k,x in block if prefix in k]
                require(len(matches)==1,'Expected one '+prefix+' per target layer')
                return matches[0]
            a,w1 = unique('lx_ep8_gemmILj5120')
            b,w2 = unique('lx_ep8_gemmILj2304')
            require(t+d <= a+.01 and a+w1 <= b+.01 and b+w2 <= end+.01
                    and w1>0 and w2>0 and isclose(end-t-d,gaps[j],abs_tol=.001),
                    'Expert timestamps outside the local FFN gap')
            yield (gaps[j], w1, w2, gaps[j]-w1-w2, reductions[j])


def summarize(series, section):
    require(len(series)==8,'Need eight rank traces')
    count=len(series[0])
    require(count>=200 and count%40==0 and all(len(s)==count for s in series),
            'Need aligned target FFN samples from eight ranks')
    n=count//40
    totals=defaultdict(float)
    winners=Counter()
    layer=defaultdict(float)
    same=0
    cross=xx=yy=0.
    for i,rows in enumerate(zip(*series)):
        slow=max(range(8),key=lambda r:rows[r][0])
        winners[slow]+=1
        averages=list(map(mean,zip(*rows)))
        same+=int(rows[slow][1]+rows[slow][2]==max(a+b for _,a,b,_,_ in rows))
        layer[i%40]+=rows[slow][0]-averages[0]
        for k,key in enumerate(('gap','w1','w2','other_gap','reduce')):
            totals[key+'_mean']+=averages[k]
            totals[key+'_excess']+=rows[slow][k]-averages[k]
        for gap,w1,w2,_,_ in rows:
            x=gap-averages[0]
            y=w1+w2-averages[1]-averages[2]
            cross+=x*y
            xx+=x*x
            yy+=y*y
    ms={k:v/(1000*n) for k,v in totals.items()}
    for k,ref in [('gap_mean','mean_gap_ms'),('gap_excess','spread_ms'),('reduce_mean','mean_reduce_ms')]:
        require(isclose(ms[k],section[ref],abs_tol=1e-5),'Incompatible reference '+ref)
    return dict(cycles=n, windows=count, ms_per_step={k:round(v,5) for k,v in ms.items()},
                same_max_fraction=same/count, most_frequent_rank_fraction=max(winners.values())/count,
                within_layer_corr=cross/(xx*yy)**.5 if xx and yy else None,
                top5_layer_excess_ms=sum(sorted(layer.values())[-5:])/(1000*n))


def from_traces(traces, data):
    require(len(traces)==8 and all(len(t)==data['cycles']+1 for t in traces),
            'Unexpected local cycle count')
    return summarize([list(unpack(t)) for t in traces], data['sections']['target_ffn'])


def scan(folder):
    read=lambda name:json.loads((folder/name).read_text())
    meta=read('summary.json')
    data=read('ranks.json')
    require(meta['prepare_mode']=='single' and meta['rank_trace'] and meta['length']==128
            and meta['profile']=='fast-qb-wo-tail-ep','Expected L128 single tail-ep')
    validate(data,8,meta['cycles'])
    series=[]
    for rank in range(8):
        paths=list((folder/'raw'/f'rank{rank}').rglob('kernel_details.csv'))
        require(len(paths)==1,'Missing or ambiguous rank CSV')
        cycles=windows(read_csv(paths[0])[0])
        series.append(cycles)
    return from_traces(series,data)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    print(json.dumps(scan(p.parse_args().folder),indent=2,allow_nan=False))
