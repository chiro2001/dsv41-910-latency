"""按一个实例的冷请求正反轮次分离缓存槽与环形元数据的收益。"""
from collections import defaultdict
import csv,sys
from statistics import mean
from compact_compare import HERE,require,normalize,validate
from compact_latency import request_metrics

EXTRA='compressed ordinary shared pure_ring mixed_ring slot_checked ring_checked'.split()
HEADER=('run sessions candidate elapsed_s tokens_s ratio forward reverse saved_forward_s '
        'saved_reverse_s saved_mean_s target_gap_s ttft_median_ms ttft_p95_ms tpot_p95_ms').split()
ARMS={1:('local','packed','ring','joint'),2:('combined','slots','ring','both')}


def verify(r):
    raw=dict(r)
    extra=tuple(int(raw.pop(k))for k in EXTRA)
    d=normalize(raw)
    b=d['sessions']
    require(b in ARMS,'会话数')
    base,pack,ring,joint=ARMS[b]
    key=d['candidate']
    active=key!='baseline'
    slots=key in (pack,joint)
    fused=key in (ring,joint)
    require((d['replays'],d['shards'],d['mixed'])==
            (64*(b-1)*active,192*b*active,192*(b-1)*active),'图或索引分片覆盖不全')
    expected=(64*b*slots,768*b*slots,768*b*slots,64*fused,64*(b-1)*fused,
              832*b*slots*2048*3,(64*b*2048*2*65+64*(2*b-1)*5)*fused)
    require(extra==expected,'缓存布局、首建次数或双算数量错误')
    return d


def compare(rows,requests):
    groups=defaultdict(list)
    data=[]
    for row in rows:
        r=verify(row)
        groups[r['run']].append(r)
        data.append(r)
    require(data,'缺少计时')
    metrics={(m[0],m[2]):m[4:7]for m in request_metrics(data,requests)}
    for n,records in groups.items():
        b=records[0]['sessions']
        arms=ARMS[b]
        validate(records,b,arms,19)
        def pair(label):
            return [r['elapsed_s'] for r in records if r['candidate']==label]
        native=pair('baseline')
        ref=pair(arms[0])
        for label in ('baseline',*arms):
            times=pair(label)
            seconds=mean(times)
            ratios=[a/c for a,c in zip(native,times,strict=True)]
            savings=[a-c for a,c in zip(ref,times,strict=True)]
            values=(seconds,b*256/seconds,mean(native)/seconds,*ratios,*savings,mean(savings),
                    seconds-mean(native)/1.3,*metrics[n,label])
            yield n,b,label,*(round(v,6)for v in values)


def read(name):
    with (HERE/name).open(encoding='utf-8') as f:return list(csv.DictReader(f))


if __name__=='__main__':
    rows=list(compare(read('cache_runs.csv'),read('cache_requests.csv')))
    w=csv.writer(sys.stdout,lineterminator='\n')
    w.writerow(HEADER)
    w.writerows(rows)
