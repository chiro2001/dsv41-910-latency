"""复核动态帧数与真实查询上界下，冷请求原生和联合方案的同实例配对。"""
import csv,sys
from statistics import mean
from compact_compare import HERE,normalize,validate,require
from compact_latency import request_metrics

PROOF='input memory_ref observed ceiling used_max qslis exit_elements different'.split()
SUMMARY=('run input sessions candidate elapsed_s tokens_s ratio forward reverse target_gap_s '
         'ttft_median_ms ttft_p95_ms tpot_p95_ms overlap_ms nonempty_gap_p95_ms').split()


def proof(row):
    raw=dict(row)
    meta=tuple(int(raw.pop(k)) for k in PROOF)
    l,ref,frames,cap,used,qsli,checked,different=meta
    plans,reused=int(raw.pop('plans')),int(raw.pop('reused'))
    r=normalize(raw)
    b=r['sessions']
    require(l in (131072,524288) and b in (2,4,8) and ref==(3069 if b==8 else 3073),
            '输入、并发或原生对照错误')
    require(2<frames<=l*b//2042+1 and qsli==4*frames and checked==250908*frames and different==0,
            '缺少实际尾段、索引或出口校验')
    require(cap==(133120 if l==131072 else 525440) and l<=used<=l+265<=cap,'实际长度或规划容量异常')
    play=r['candidate']=='joint'
    require(r['replays']==frames*play and plans+reused==r['shards'] and 0<=reused<=2*plans,
            '尾图或索引计划覆盖不符')
    if play:
        require(l*b//2048-1<=r['shards']//3<=l*b//2042+1 and r['shards']%3==r['mixed']%3==0
                and 3*frames<=r['mixed']<=r['shards'],'完整查询或混排覆盖不符')
    else:
        require(r['shards']==r['mixed']==0,'原生组有额外分片')
    return r,meta,(plans,reused)


def compare(rows,requests):
    runs=[]
    proofs=set()
    layouts=set()
    for item in rows:
        r,p,k=proof(item)
        runs.append(r)
        proofs.add((r['run'],*p))
        if r['candidate']=='joint':
            layouts.add((r['replays'],r['shards'],r['mixed'],*k))
    require(len(proofs)==len(layouts)==1,'不同实验混用或两次覆盖不一致')
    n,l,*_=proofs.pop()
    b=runs[0]['sessions']
    validate(runs,b,['joint'],8)
    metrics={m[2]:m[4:7] for m in request_metrics(runs,requests)}
    control=[runs[0]['elapsed_s'],runs[-1]['elapsed_s']]
    for arm in ('baseline','joint'):
        group=[r for r in runs if r['candidate']==arm]
        pair=[r['elapsed_s']for r in group]
        t=mean(pair)
        ratio=[x/y for x,y in zip(control,pair,strict=True)]
        estimates=(t,b*256/t,mean(control)/t,*ratio,t-mean(control)/1.3,*metrics[arm],
                   mean(s['common_ms']for s in group),max(s['gap_p95_ms']for s in group))
        yield n,l,b,arm,*(round(v,6)for v in estimates)


def read(file):
    with (HERE/file).open(encoding='utf-8') as f:
        return list(csv.DictReader(f))


if __name__=='__main__':
    results=list(compare(read('long_runs.csv'),read('long_requests.csv')))
    w=csv.writer(sys.stdout,lineterminator='\n')
    w.writerow(SUMMARY)
    w.writerows(results)
