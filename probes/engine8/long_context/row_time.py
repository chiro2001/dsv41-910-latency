"""同实例行号派发候选的对称轮换。每个形状单独预热与校验，不把预热样本纳入配对。"""
import csv
import math
import sys

from qli_engine import load, require, FIELDS

ARMS={3111:('row_ids',),3114:('full','wait','picked')}


def order(run):
    for length,output in ((8192,64),(131072,256)):
        yield length,output,'baseline','control',-1
        for arm in ARMS[run]:
            for mode in ('check','on'):
                yield length,output,arm,mode,-1
        if length==8192:
            continue
        for arm in ('baseline',*ARMS[run],*reversed(ARMS[run]),'baseline'):
            yield length,output,arm,('control' if arm=='baseline' else 'on'),0


def validate(rows,native):
    reference={int(r['input']):tuple(int(r[k]) for k in
               ('output','drafts','draft_tokens','verified','accepted')) for r in native
               if int(r['run'])==3073 and r['sessions']=='1'}
    require(len({(r['run'],r['peak_ratio'],r['free_mib'])for r in rows})==1,'进程或峰值不一致')
    run=int(rows[0]["run"])
    require(run in ARMS and len(rows)==len(list(order(run))),'请求未完成')
    for i,(r,expected) in enumerate(zip(rows,order(run),strict=True),1):
        length,out,arm,mode,period=expected
        require((int(r['input']),int(r['output']),r['arm'],r['mode'],int(r['period']))==expected
                and int(r['case'])==i and int(r['sessions'])==1,'轮换错误')
        require(float(r['peak_ratio'])<=1.02 and float(r['peak_ratio'])>0
                and int(r['free_mib'])>=1024,'显存')
        require(tuple(int(r[k])for k in FIELDS)==reference[length],'原生计数不符')
        n=length//2048*20
        require(tuple(int(r[k])for k in ('calls','native','checked','replaced'))==
                (n,0 if mode=='on' else n,n if mode=='check' else 0,n if mode=='on' else 0),
                '覆盖或原生回退异常')
        times=[float(r[k]) for k in ('elapsed_s','max_ttft_ms','max_decode_s')]
        require(all(math.isfinite(t) and t>0 for t in times)
                and abs(times[0]-times[1]/1000-times[2])<.05,'请求时间')


def compare(rows,native):
    validate(rows,native)
    pairs={arm:[]for arm in ('baseline',*ARMS[int(rows[0]['run'])])}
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
    src={3111:'row_pairs.csv',3114:'quant_pairs.csv'}
    run=int(sys.argv[1]) if len(sys.argv)==2 else 3111
    rows=load(src[run])
    require(all(int(r['run'])==run for r in rows),'实验编号不同')
    data=list(compare(rows,load('native_calls.csv')))
    writer=csv.writer(sys.stdout,lineterminator='\n')
    writer.writerow('arm elapsed_s tps ratio forward reverse ttft_ms ttft_ratio mean_tpot_ms'.split())
    writer.writerows(data)
