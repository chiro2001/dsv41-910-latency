"""按真实投影数据依赖复核长提示首块的 22 项差异统计。"""
from collections import defaultdict
import csv
from math import isfinite
from pathlib import Path
import sys

STAGES=('entry attn_pre_x attn_in sparse rotated wo_a_in wo_a_out wo_b_in ar_in ar_out '
        'attn_out ffn_x ffn_residual attn_pre attn_post attn_comb mhc_residual mhc_x '
        'mhc_pre mhc_post mhc_comb moe_in').split()
PROJECTION=STAGES[3:11]
COLUMNS=('run split_ar path stage copies type elements changed_copies first_min first_max last_min last_max rows_min '
         'rows_max elements_min elements_max max_abs rel_l2_max new_rows_max').split()
SUMMARY='run split_ar path projection_first ar_in_rows ar_out_rows ar_new_rows attn_pre_new mhc_new moe_rows miss4 miss8 miss16 miss32'.split()


def check(ok,reason):
    if not ok:raise ValueError(reason)


def tile(row):
    check(set(row)==set(COLUMNS),'列不符')
    v={}
    for k,x in row.items():
        if k in ('stage','path','type'):v[k]=x
        elif k in ('max_abs','rel_l2_max'):
            v[k]=float(x)
            check(isfinite(v[k]) and v[k]>=0,'非法误差')
        else:v[k]=int(x)
    n=v['elements']
    check(n>0 and n%4096==0 and v['copies']==8 and v['run']>0 and v['split_ar']in (0,1)
          and v['path'] in ('mega','split') and v['type'] in ('bfloat16','float16','float32'),
          '未知形状、分支或类型')
    width=n//4096
    for k in ('rows','elements','first','last'):
        check(v[k+'_min']<=v[k+'_max'],'上下界颠倒')
    changed=v['changed_copies']
    check(0<=changed<=8 and 0<=v['new_rows_max']<=v['rows_max']<=4096,'发生差异的路或行不符')
    for label,has in [('min',changed==8),('max',changed>0)]:
        i,j,r,e=(v[k+'_'+label]for k in ('first','last','rows','elements'))
        if has:
            check(0<=i<=j<4096 and 1<=r<=v['last_max']-v['first_min']+1 and r<=e<=width*r,'位差数量不符')
        else:check((i,j,r,e)==(-1,-1,0,0),'相等位置不符')
    if not changed:check(v['max_abs']==v['rel_l2_max']==0,'逐位相同时应无误差')
    return v


def misses(row):
    # 只用已能确认完整连续区间的位差记录，禁止猜测中间有无空洞。
    for field in ('first','last','rows'):
        check(row[field+'_min']==row[field+'_max'],'各路区间不同')
    a,b,r=row['first_min'],row['last_min'],row['rows_min']
    check(not r or b-a+1==r,'无法从计数复原完整区间')
    for count in (4,8,16,32):
        yield sum((a<=pos<=b)!=((pos%2048)*count//2048!=pos*count//4096) for pos in range(4096))


def report(records):
    runs=defaultdict(list)
    for row in records:
        v=tile(row)
        runs[v['run']].append(v)
    check(runs,'空表')
    for n,group in runs.items():
        check([v['stage']for v in group]==STAGES,'检查点顺序或覆盖')
        check(len({(v['path'],v['split_ar']) for v in group})==1,'路径不一致')
        path,split=group[0]['path'],group[0]['split_ar']
        d={v['stage']:v for v in group}
        for key in ('ar_in','ar_out','attn_out','ffn_x'):
            check((d[key]['type'],d[key]['elements'])==('bfloat16',4096*5120),'规约宽度')
        def rows(key):return d[key]['rows_max']
        def fresh(names):return max(d[k]['new_rows_max'] for k in names)
        first=next((key for key in PROJECTION if rows(key)),'none')
        yield (n,split,path,first,rows('ar_in'),rows('ar_out'),d['ar_out']['new_rows_max'],
               fresh(('attn_pre_x','attn_pre','attn_post','attn_comb')),
               fresh(STAGES[16:21]),rows('moe_in'),*misses(d['ar_out']))


if __name__=='__main__':
    with Path(__file__).with_suffix('.csv').open(encoding='utf-8') as f:
        rows=list(report(csv.DictReader(f)))
    w=csv.writer(sys.stdout,lineterminator='\n')
    w.writerow(SUMMARY)
    w.writerows(rows)
