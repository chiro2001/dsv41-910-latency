"""八路完整冷请求，分别计算相对原生及仅改变共享专家规约的增量。"""
import csv,sys
from statistics import mean
from compact_compare import normalize,require,validate
from compact_latency import request_metrics
from long_pair import read

HEADER=('run sessions candidate elapsed_s tokens_s ratio forward reverse incremental_ratio '
        'incremental_forward_ms incremental_reverse_ms incremental_ms gap_s ttft_median_ms '
        'ttft_p95_ms tpot_p95_ms').split()


def verify(item):
    raw=dict(item)
    proof=[int(raw.pop(k))for k in ('calls','controls','diff','nonfinite')]
    r=normalize(raw)
    b=r['sessions']
    active=r['candidate']!='baseline'
    n=1280*b if r['candidate']=='scatter' else 0
    require(b in (1,2) and proof==[n,n,0,0],'共享专家检查或计时覆盖错误')
    require((r['shards'],r['mixed'],r['replays'])==
            (192*b*active,192*(b-1)*active,64*(b-1)*active),'查询分片、混排或回放次数错误')
    return r


def compare(rows,requests):
    runs=[verify(item)for item in rows]
    require(len(runs)==12 and len({r['run']for r in runs})==1,'实验不完整或跨实例')
    require(len({(r['peak_ratio'],r['free_mib'])for r in runs})==1,'全实例显存口径不符')
    metrics={(m[1],m[2]):m[4:7]for m in request_metrics(runs,requests)}
    for b in (1,2):
        sub=[r for r in runs if r['sessions']==b]
        validate(sub,b,['stack','scatter'],11*b)
        def times(key):
            return [r['elapsed_s']for r in sub if r['candidate']==key]
        base,stack=times('baseline'),times('stack')
        for arm in ('baseline','stack','scatter'):
            pair=times(arm)
            ratio=[x/y for x,y in zip(base,pair,strict=True)]
            local=base if arm=='baseline' else stack
            change=[1000*(x-y)for x,y in zip(local,pair,strict=True)]
            t=mean(pair)
            stats=(t,256*b/t,mean(base)/t,*ratio,mean(local)/t,*change,mean(change),
                   t-mean(base)/1.30,*metrics[b,arm])
            yield sub[0]['run'],b,arm,*(round(x,6)for x in stats)


if __name__=='__main__':
    rows=list(compare(read('scatter_runs.csv'),read('scatter_requests.csv')))
    w=csv.writer(sys.stdout,lineterminator='\n')
    w.writerow(HEADER)
    w.writerows(rows)
