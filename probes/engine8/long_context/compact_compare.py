"""按同实例正反顺序复算，只接受无插桩长请求及规定的图覆盖。"""
from collections import defaultdict
import csv
from math import isfinite
from pathlib import Path
from statistics import mean
import sys

HERE=Path(__file__).resolve().parent
HEADER=('run sessions candidate native_tps candidate_tps ratio forward reverse saved_s '
        'first_ttft_s last_ttft_s slow_tpot_ms overlap_ms worst_gap_p95_ms target_gap_s').split()
FIELDS=('run case sessions candidate mode replays shards mixed elapsed_s ttft_min_ms ttft_max_ms '
        'tpot_min_ms tpot_max_ms common_ms intervals gap_median_ms gap_p95_ms gap_max_ms '
        'drafts proposed verified accepted peak_ratio free_mib').split()
INTS=set('run case sessions replays shards mixed intervals drafts proposed verified accepted free_mib'.split())


def require(ok,reason):
    if not ok:raise ValueError(reason)


def normalize(r):
    require(set(r)==set(FIELDS),'列不完整')
    out={}
    for k,v in r.items():
        if k in ('candidate','mode'):out[k]=v
        elif k in INTS:out[k]=int(v)
        else:
            out[k]=float(v)
            require(isfinite(out[k]),'非有限时长')
    return out


def validate(records,b,labels,first):
    order=['baseline',*labels,*reversed(labels),'baseline']
    require(all(r['sessions']==b for r in records),'并发档不符')
    require([r['candidate'] for r in records]==order,'缺少成对计时')

    common=('sessions','intervals','drafts','proposed','verified','accepted','peak_ratio','free_mib')
    require(len({tuple(r[k]for k in common)for r in records})==1,'配对统计发生变化')
    for j,r in enumerate(records,first):
        active=r['candidate']!='baseline'
        require(r['case']==j and r['mode']==('on' if active else 'control'),'校验或预热混入')
        require(r['intervals']>0 and 0<r['drafts']*5==r['proposed']==r['verified']
                and 0<=r['accepted']<=r['verified'],'投机计数')
        require(0<r['peak_ratio']<=1.02 and r['free_mib']>=1024,'显存超限')
        require(0<r['ttft_min_ms']<=r['ttft_max_ms']<1000*r['elapsed_s'] and
                0<r['tpot_min_ms']<=r['tpot_max_ms'] and
                0<=r['gap_median_ms']<=r['gap_p95_ms']<=r['gap_max_ms'] and
                0<=r['common_ms']<=r['tpot_min_ms']*255+.01,'请求时间错误')


def compare(rows):
    trials=defaultdict(list)
    for raw in rows:
        r=normalize(raw)
        trials[r['run']].append(r)
    require(trials,'空记录')
    for run,records in trials.items():
        b=records[0]['sessions']
        require(b in (2,4),'未知并发')
        labels=['graph','joint'] if b==2 else ['joint']
        validate(records,b,labels,11 if b==2 else 7)
        for r in records:
            active=r['candidate']!='baseline'
            joint=r['candidate']=='joint'
            require(r['replays']==(64 if b==2 else 147)*active,'七行覆盖')
            require(r['shards']==3*64*b*joint and 0<=r['mixed']<=r['shards'] and
                    (not joint or r['mixed']>=3*r['replays']),'查询分片未覆盖')
        a,z=records[0]['elapsed_s'],records[-1]['elapsed_s']
        native=(a+z)/2
        for label in labels:
            group=[r for r in records if r['candidate']==label]
            def average(k):return mean(r[k]for r in group)
            t=average('elapsed_s')
            values=(b*256/native,b*256/t,native/t,a/group[0]['elapsed_s'],z/group[1]['elapsed_s'],
                    native-t,average('ttft_min_ms')/1000,average('ttft_max_ms')/1000,
                    average('tpot_max_ms'),average('common_ms'),max(r['gap_p95_ms']for r in group),
                    t-native/1.30)
            yield (run,b,label,*(round(x,6)for x in values))


if __name__=='__main__':
    with (HERE/'compact_runs.csv').open(encoding='utf-8') as f:
        result=list(compare(csv.DictReader(f)))
    w=csv.writer(sys.stdout,lineterminator='\n')
    w.writerow(HEADER)
    w.writerows(result)
