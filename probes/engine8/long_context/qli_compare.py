"""核对多候选在同一引擎中的顺序、通信量和覆盖。只比较同一形状。"""
import csv
import sys
import math
from itertools import groupby
from statistics import mean

from prefill_session import schedule, require
from qli_engine import load, FIELDS

INDEX={'query':['index'],'local':['post']}
SHAPES=[(8192,1,64),(8192,2,64),(131072,1,256),(131072,2,256)]


def validate(rows,native):
    steps=schedule(INDEX,SHAPES)[1:]
    require(len(steps)==len(rows),'记录不完整')
    ref={(int(r['input']),int(r['sessions'])):tuple(int(r[k])for k in
        ('output','drafts','draft_tokens','verified','accepted'))for r in native if r['run']=='3073'}
    require(len({(r['run'],r['peak_ratio'],r['free_mib']) for r in rows})==1,'记录来自不同进程')
    for i,(r,step) in enumerate(zip(rows,steps,strict=True),1):
        arm,mode,length,batch,out,period=step
        require((r['arm'],r['mode'],int(r['input']),int(r['sessions']),int(r['output']),int(r['period']))==step
                and int(r['case'])==i,'轮换顺序错误')
        require(0<float(r['peak_ratio'])<=1.02 and int(r['free_mib'])>=1024,'显存')
        counts=tuple(int(r[k])for k in FIELDS)
        require(counts==ref.setdefault((length,batch),counts) and 0<=counts[4]<=counts[2]==counts[3]==5*counts[1],
                '配对投机计数不符')
        calls,parts,mixed,plans,reused,sort,words=(int(r[k]) for k in
            ('calls','parts','mixed','plans','reused','sorted_rows','packet_words'))
        blocks=length//2048
        require(calls==3*(blocks*batch+batch-1),'整块或短尾缺失')
        if mode=='control':
            require((parts,mixed,plans,reused,sort,words)==(0,)*6,'控制意外改变路径')
        else:
            require((parts,mixed,plans,reused)==(blocks*batch*3,blocks*(batch-1)*3,blocks*batch,blocks*batch*2),
                    '生成或复用覆盖不同')
            local=arm=='local'
            require(sort==parts*2048*(1 if local else 8),'行数')
            def size(n):
                return n*512 if not local else n*512*(2 if mode=='check' else 1)+(n+7)//8*8
            require(words==size(256)*(parts-mixed)+size(258)*mixed,'聚合大小')
        elapsed,first,last,slow,fast,shared=(float(r[k]) for k in
            ('elapsed_s','first_ttft_ms','last_ttft_ms','max_tpot_ms','min_tpot_ms','common_ms'))
        require(math.isfinite(elapsed) and elapsed>0 and 0<first<=last<elapsed*1000+1
                and 0<fast<=slow and 0<=shared<=fast*(out-1)+.01 and
                last+fast*(out-1)<=elapsed*1000+2 and first+slow*(out-1)<=elapsed*1000+2,
                '时间边界异常')


def compare(rows,native):
    validate(rows,native)
    for (length,batch),group in groupby((r for r in rows if r['period']=='0'),
                                        lambda r:(int(r['input']),int(r['sessions']))):
        records=list(group)
        a,b=float(records[0]['elapsed_s']),float(records[-1]['elapsed_s'])
        for arm in ('baseline',*INDEX):
            pair=[r for r in records if r['arm']==arm]
            x,y=(float(r['elapsed_s'])for r in pair)
            ts=[mean(float(r[k])for r in pair) for k in
                ('first_ttft_ms','last_ttft_ms','max_tpot_ms','min_tpot_ms','common_ms')]
            yield (length,batch,arm,*(round(v,6) for v in
                  ((x+y)/2,2*batch*256/(x+y),(a+b)/(x+y),a/x,b/y,*ts)))


if __name__=='__main__':
    rows=list(compare(load('qli_order.csv'),load('native_calls.csv')))
    w=csv.writer(sys.stdout,lineterminator='\n')
    w.writerow('input sessions arm elapsed_s tps ratio forward reverse first_ttft_ms last_ttft_ms max_mean_tpot_ms min_mean_tpot_ms common_ms'.split())
    w.writerows(rows)
