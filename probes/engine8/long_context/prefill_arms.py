"""同实例三候选的对称轮换。每个形状单独预热与校验，不把预热样本纳入配对。"""
import csv
from pathlib import Path
import math
import sys

from qli_engine import load, require, FIELDS

ARMS=('query','finalize','both')


def order():
    for length,output in ((8192,64),(131072,256)):
        yield length,output,'baseline','control',-1
        for arm in ARMS:
            for mode in ('check','on'):
                yield length,output,arm,mode,-1
        if length==8192:
            continue
        for arm in ('baseline',*ARMS,*reversed(ARMS),'baseline'):
            yield length,output,arm,('control' if arm=='baseline' else 'on'),0


def validate(rows,native):
    reference={int(r['input']):tuple(int(r[k]) for k in
               ('output','drafts','draft_tokens','verified','accepted')) for r in native
               if int(r['run'])==3073 and r['sessions']=='1'}
    require(len({(r['run'],r['peak_ratio'],r['free_mib'])for r in rows})==1,'进程或峰值不一致')
    require(len(rows)==len(list(order())),'请求未完成')
    for i,(r,expected) in enumerate(zip(rows,order(),strict=True),1):
        length,out,arm,mode,period=expected
        require((int(r['input']),int(r['output']),r['arm'],r['mode'],int(r['period']))==expected
                and int(r['case'])==i and int(r['sessions'])==1,'轮换错误')
        require(float(r['peak_ratio'])<=1.02 and float(r['peak_ratio'])>0
                and int(r['free_mib'])>=1024,'显存')
        require(tuple(int(r[k])for k in FIELDS)==reference[length],'原生计数不符')
        n=length//2048
        index=arm in ('query','both')
        tp=arm in ('finalize','both')
        require(int(r['index_calls'])==(3*n if index or arm=='baseline' else 0)
                and int(r['index_parts'])==(3*n if index else 0)
                and int(r['tp_calls'])==(20*n if tp or arm=='baseline' else 0)
                and int(r['tp_contiguous'])==(20*n if tp else 0) and int(r['mixed'])==0,'候选覆盖')
        plans,reused=int(r['plans']),int(r['reused'])
        require(plans>=0 and 0<=reused<=2*plans and plans+reused==int(r['index_parts']),'计划复用计数')
        times=[float(r[k]) for k in ('elapsed_s','max_ttft_ms','max_decode_s')]
        require(all(math.isfinite(t) and t>0 for t in times)
                and abs(times[0]-times[1]/1000-times[2])<.05,'请求时间')


def compare(rows,native):
    validate(rows,native)
    pairs={arm:[]for arm in ('baseline',*ARMS)}
    for r in rows:
        if int(r['period'])==0:
            pairs[r['arm']].append(tuple(float(r[k])for k in ('elapsed_s','max_ttft_ms','max_decode_s')))
    x,y=pairs['baseline']
    for arm,(a,b) in pairs.items():
        ms=(a[1]+b[1])/2
        yield (arm,*(round(t,6) for t in (
            (a[0]+b[0])/2,512/(a[0]+b[0]),(x[0]+y[0])/(a[0]+b[0]),x[0]/a[0],y[0]/b[0],
            ms,2*ms/(x[1]+y[1]),(a[2]+b[2])*1000/510)))


if __name__=='__main__':
    data=list(compare(load('prefill_pairs.csv'),load('native_calls.csv')))
    writer=csv.writer(sys.stdout,lineterminator='\n')
    writer.writerow('arm elapsed_s tps ratio forward reverse ttft_ms ttft_ratio mean_tpot_ms'.split())
    writer.writerows(data)
