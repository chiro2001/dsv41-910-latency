"""分别核对一次冷请求的两种时钟。仅使用相同计时域内最慢一路的排他区间。"""
import csv
from math import isfinite
from pathlib import Path
import sys

HEADERS='input clock frames with_spec native_ttft_ms trace_ttft_ms total_ms'.split()
STAGES='host_input embedding body norm forward_end transition sample post draft gap'.split()
SUMMARY='input clock frames trace_ratio body_ms_per_frame outer_ms_per_frame outer_pct draft_pct gap_pct'.split()


def require(ok,msg):
    if not ok:raise ValueError(msg)


def report(rows):
    expected=[(n,c) for n in (8192,131072,524288) for c in ('device','host')]
    require(len(rows)==len(expected),'两种时钟或形状不全')
    paired={}
    for (n,clock),r in zip(expected,rows,strict=True):
        require(set(r)==set(HEADERS+[s+'_ms'for s in STAGES]),'列')
        frames=int(r['frames'])
        spec=int(r['with_spec'])
        require((int(r['input']),r['clock'])==(n,clock)and 2048*frames==n and 0<=spec<=frames,'帧或时钟')
        native,trace,total=(float(r[x])for x in HEADERS[-3:])
        require(all(isfinite(x)and x>0 for x in (native,trace,total)),'首发时长')
        key=(native,trace,spec)
        require(paired.setdefault(n,key)==key,'两种时钟的请求参考不同')
        d={s:float(r[s+'_ms'])for s in STAGES}
        require(all(isfinite(x)and x>=0 for x in d.values())and d['body']>0,'排他区间')
        require(abs(sum(d.values())-total)<.01,'阶段与总计不符')
        outer=sum(v for k,v in d.items() if k!='body')
        data=(trace/native,d['body']/frames,outer/frames,100*outer/total,
              100*d['draft']/total,100*d['gap']/total)
        yield n,clock,frames,*(round(x,6)for x in data)


if __name__=='__main__':
    with Path(__file__).with_suffix('.csv').open(encoding='utf-8')as f:
        result=list(report(list(csv.DictReader(f))))
    w=csv.writer(sys.stdout,lineterminator='\n')
    w.writerow(SUMMARY)
    w.writerows(result)
