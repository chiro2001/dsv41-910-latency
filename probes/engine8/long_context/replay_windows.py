"""分开统计预填充、混合和短尾帧。整帧取最慢路，子段全部保留同一路。"""
from collections import defaultdict
from itertools import groupby
from statistics import median
import csv
from math import isfinite
from pathlib import Path
import sys

FIELDS=('frame','head','tail','cache','late','before_late','after_late')
HEADER=('input sessions path full decode_rows valid physical head_route tail_route frames '
        'coarse fine host_head_ms host_tail_ms').split()+[k+'_ms'for k in FIELDS]
HERE=Path(__file__).resolve().parent


def require(valid,why):
    if not valid:raise ValueError(why)


def timing(r):
    sampled,detail=int(r['sampled']),int(r['detail'])
    values={k:float(r[k+'_us']) for k in FIELDS if r[k+'_us']!=''}
    require(sampled in (0,8) and detail in (0,1) and
            all(isfinite(x) and x>=0 for x in values.values()),'样本数量或时长异常')
    if not sampled:
        require(not values and not detail,'无采样帧出现设备数据')
        return {}
    expected={'frame','head','tail'}
    if int(r['written']):expected.add('cache')
    if int(r['valid']):expected.update(('before_late','late','after_late'))
    require(expected==values.keys(),'主流事件缺失')
    def close(key,children):
        require(abs(values[key]-sum(values[c] for c in children))<max(2,values[key]*.001),'分段未闭合')
    close('frame',('head','tail'))
    if 'late'in values:
        close('tail',('before_late','late','after_late'))
    require(values.get('cache',0)<=values.get('before_late',values['tail'])+2,'缓存写入不在回放时间窗内')
    return values


def summarize(rows):
    counts={}
    for shape,batch in groupby(rows,lambda r:(int(r['input']),int(r['sessions']))):
        length,n=shape
        require(shape not in counts and n in (1,2,4,8) and length in (8192,131072,524288),'负载不符')
        groups=defaultdict(list)
        prefills=0
        for j,r in enumerate(batch,1):
            p,d,a,b,v,w=(int(r[k]) for k in ('prefill_rows','decode_rows','prefill_reqs','decode_reqs','valid','physical'))
            require(int(r['chunk'])==j and 1<=a<=p and 0<=b<=d and a+b<=n and p+d<=2048,'请求计数或帧编号')
            prefills+=p
            path=r['path']
            require(path in ('skip','compact','full') and 0<=v<=w<=2048 and (v==0)==(path=='skip')
                    and (r['tail_route']=='-')==(v==0),'执行宽度或通信')
            require(int(r['written'])in (0,p+d) and v>=d,'共享写入或解码行不全')
            key=path,int(p+d==2048),d,v,w,r['head_route'],r['tail_route']
            times=timing(r)
            host=[int(r[k]) for k in ('host_head_us','host_tail_us')]
            require(min(host)>=0,'主机时间')
            groups[key].append((int(r['detail']),times,host))
        require(prefills==length*n,'预填充行数与输入不同')
        counts[shape]=prefills
        for key,items in groups.items():
            coarse=[t for detail,t,h in items if not detail and t]
            hosts=[h for detail,t,h in items if not detail]
            def ms(values):
                return round(median(values)/1000,5) if values else ''
            yield (*shape,*key,len(items),len(coarse),sum(x[0] for x in items),
                   *(ms([v[i]for v in hosts]) for i in range(2)),
                   *(ms([v[k]for v in coarse if k in v]) for k in FIELDS))
    require(counts,'空记录')


if __name__=='__main__':
    with (HERE/'replay_frames.csv').open()as f:
        table=list(summarize(csv.DictReader(f)))
    w=csv.writer(sys.stdout,lineterminator='\n')
    w.writerow(HEADER)
    w.writerows(table)
