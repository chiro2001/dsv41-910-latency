"""冷双请求的原生与分片对照。每条请求的平均 TPOT 包含并发预填充的停顿。"""
import csv
import math
import sys
from itertools import groupby

from qli_engine import load, require, MODES, FIELDS


def evaluate(records, native):
    ref, = (r for r in native if r['run']=='3073' and r['sessions']=='2' and r['input']=='131072')
    counts = tuple(int(ref[k]) for k in ('output','drafts','draft_tokens','verified','accepted'))
    seen=set()
    for run, rows in groupby(records,key=lambda r:r['run']):
        rows=list(rows)
        require(run not in seen and len(rows)==7, '重复或缺少请求')
        seen.add(run)
        require(len({(r['peak_ratio'],r['free_mib']) for r in rows})==1,'显存采样')
        for i,(r,mode) in enumerate(zip(rows,MODES,strict=True)):
            require((r['case'],r['input'],r['mode'])==(str(i+4),'131072',mode),'执行次序')
            require(tuple(int(r[k]) for k in FIELDS)==counts,'投机计数')
            require(tuple(int(r[k]) for k in ('calls','custom_calls','mixed'))==
                    ((387,0,0) if mode=='control' else (387,384,192)), '混合块或回退覆盖')
            require(0<float(r['peak_ratio'])<=1.02 and int(r['free_mib'])>=1024,'显存')
            elapsed=float(r['elapsed_s'])
            first=[float(r[f'ttft_{s}_ms'])/1000 for s in (1,2)]
            decode=[float(r[f'decode_{s}_s']) for s in (1,2)]
            require(all(math.isfinite(v) and 0<v<=elapsed for v in first+decode), '计时')
            last=[a+b for a,b in zip(first,decode)]
            require(abs(max(last)-elapsed)<.05 and abs(min(last)-max(first)-float(r['common_s']))<.05,
                    '发出窗口不一致')
        a,b,c,d=rows[3:]
        def metrics(x,y):
            total=float(x['elapsed_s'])+float(y['elapsed_s'])
            first=[(float(x[f'ttft_{i}_ms'])+float(y[f'ttft_{i}_ms']))/2 for i in (1,2)]
            mean=[(float(x[f'decode_{i}_s'])+float(y[f'decode_{i}_s']))*1000/510 for i in (1,2)]
            return 1024/total,first,mean
        base,t0,p0=metrics(a,d)
        cand,t1,p1=metrics(b,c)
        yield (run,*(round(x,5)for x in (base,cand,cand/base,
               float(a['elapsed_s'])/float(b['elapsed_s']),float(d['elapsed_s'])/float(c['elapsed_s']),
               *t0,*t1,*p0,*p1)))
    require(seen,'没有请求')


if __name__=='__main__':
    data=list(evaluate(load('qli_pairs.csv'),load('native_calls.csv')))
    w=csv.writer(sys.stdout,lineterminator='\n')
    w.writerow('run control_tps on_tps ratio forward reverse base_ttft1_ms base_ttft2_ms on_ttft1_ms on_ttft2_ms base_tpot1_ms base_tpot2_ms on_tpot1_ms on_tpot2_ms'.split())
    w.writerows(data)
