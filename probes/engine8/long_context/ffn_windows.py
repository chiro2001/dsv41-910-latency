"""主流上的前二十层预填充诊断。窗口含等待，不能直接解释为独立通信耗时。"""
import csv
import math
from pathlib import Path
import sys


def require(test, reason):
    if not test:
        raise ValueError(reason)


def summarize(rows):
    expected=[(n,k) for n in (131072,524288) for k in (3,n//4096,n//2048-2,n//2048)]
    require(len(rows)==len(expected),'采样块数错误')
    for row,(length,chunk) in zip(rows,expected):
        last=chunk==length//2048
        require((int(row['input']),int(row['chunk']),int(row['tail']))==
                (length,chunk,128 if last else 0), '形状或次序不同')
        require((row['neighbor_us']=='')==last, '邻块不全')
        values={k[:-3]:float(x) for k,x in row.items() if k.endswith('_us') and x!=''}
        require(all(math.isfinite(x) and x>=0 for x in values.values()),'无效时间')
        require(values['block']>=values['ffn']>0 and (last or values['neighbor']>0),'外层区间')
        for parent,children in (
                ('ffn',('moe',)),
                ('moe',('comm_prepare','experts','comm_finalize')),
                ('experts',('w1act','w2','a2a_dispatch','a2a_combine')),
                ('a2a_dispatch',('pre_dispatch','post_dispatch','payload')),
                ('pre_dispatch',('split_counts',)),
                ('a2a_combine',('pre_combine','post_combine','return'))):
            require(sum(values[x]for x in children)<=values[parent]+0.004,'嵌套时间超过父段')
        require(values['split_overlap_cap']<=values['split_counts']+0.001,'重叠上限')
        gmm=values['w1act']+values['w2']
        total=values['block']
        parts=[values['ffn'],values['a2a_dispatch'],values['payload'],gmm,values['a2a_combine'],
               values['return'],values['comm_finalize'],values['split_counts'],values['split_overlap_cap']]
        yield (length,chunk,round(total/1000,4),'' if last else round(total/values['neighbor'],4),
               *(round(x/1000,4) for x in parts))


if __name__=='__main__':
    with Path(__file__).with_name('ffn_timings.csv').open() as src:
        result=list(summarize(list(csv.DictReader(src))))
    w=csv.writer(sys.stdout,lineterminator='\n')
    w.writerow('input chunk block_ms ratio_to_neighbors ffn_ms dispatch_ms payload_window_ms projections_ms combine_ms return_window_ms finalize_ms counts_ms counts_overlap_cap_ms'.split())
    w.writerows(result)
