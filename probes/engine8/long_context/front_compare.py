"""在同一次加载中，分别核对两项前段改动及二者的交互。"""
import csv
from statistics import mean
import sys
from compact_compare import HERE, normalize, require, validate
from compact_latency import request_metrics

ARMS=('joint','early','contiguous','combined')
HEADER=('candidate elapsed_s tokens_s ratio forward reverse saved_forward_s saved_reverse_s '
        'saved_mean_s target_gap_s ttft_median_ms ttft_p95_ms tpot_p95_ms').split()


def compare(runs,requests):
    data=[]
    for raw in runs:
        row=dict(raw)
        extras=[int(row.pop(k))for k in ('issued','gathers','terminal')]
        r=normalize(row)
        arm=r['candidate']
        active=arm!='baseline'
        early=arm in ('early','combined')
        contiguous=arm in ('contiguous','combined')
        require(extras==[128*early,2560*contiguous,20*contiguous],'提前回读或连续聚合覆盖异常')
        require((r['replays'],r['shards'],r['mixed'])==(64*active,384*active,192*active),
                '后段图或索引分片覆盖异常')
        data.append(r)
    require(len({r['run']for r in data})==1,'不同加载混用')
    validate(data,2,ARMS,19)
    metrics={r[2]:r[4:7]for r in request_metrics(data,requests)}
    def times(arm):
        return [r['elapsed_s']for r in data if r['candidate']==arm]
    native=times('baseline')
    joint=times('joint')
    for arm in ('baseline',*ARMS):
        pair=times(arm)
        seconds=mean(pair)
        ratios=[a/b for a,b in zip(native,pair,strict=True)]
        saved=[a-b for a,b in zip(joint,pair,strict=True)]
        values=(seconds,512/seconds,mean(native)/seconds,*ratios,*saved,mean(saved),
                seconds-mean(native)/1.30,*metrics[arm])
        yield (arm,*(round(v,6)for v in values))


def read(file):
    with (HERE/file).open(encoding='utf-8') as f:
        return list(csv.DictReader(f))


if __name__=='__main__':
    rows=list(compare(read('front_runs.csv'),read('front_requests.csv')))
    w=csv.writer(sys.stdout,lineterminator='\n')
    w.writerow(HEADER)
    w.writerows(rows)
