"""复算不同调度预算下，首层共享专家的输入、规约和合并结果。"""
import csv
from itertools import groupby
from math import isfinite
from pathlib import Path
import sys

SITES="""moe_in gathered routed_out shared_out shared_raw routed_raw route_gate_in route_gate_out
shared_gate_in ar0_in ar0_out shared_gate_out mix_shared mix_routed scaled_shared scaled_routed
add_shared add_routed add_out mix_out final_gate_in final_gate_out runner_out model_out moe_out layer_out""".split()
HEADER="""run pieces sites checks_per_worker first_changed_site shared_different routed_different
moe_different layer_different changed_rows first last""".split()


def need(ok, why):
    if not ok:
        raise ValueError(why)


def stats(rows):
    seen=set()
    for run, group in groupby(rows, key=lambda v:int(v['run'])):
        data=list(group)
        need(run not in seen and [v['site'] for v in data]==SITES,'批次或检查点缺失')
        seen.add(run)
        pieces=int(data[0]['pieces'])
        need(pieces in (1,2),'非法规约次数')
        table={}
        total=0
        for r in data:
            key=r['site']
            width=20480 if key=='layer_out' else 5120
            need(int(r['pieces'])==pieces and int(r['copies'])==8 and int(r['width'])==width
                 and int(r['checked'])==4096*width,'覆盖不符')
            a,b,n,d=(int(r[k]) for k in ('first','last','rows','different'))
            err,l2=(float(r[k]) for k in ('max_abs','relative_l2'))
            need(all(isfinite(v) and v>=0 for v in (err,l2)),'非有限误差')
            if n:
                need(0<=a<=b<4096 and 0<n<=b-a+1 and n<=d<=n*width,'位差数目错误')
            else:
                need(a==b==-1 and d==err==l2==0,'零差异统计错误')
            table[key]=(d,n,a,b,err,l2)
            total+=4096*width
        need(all(table[k][0]==0 for k in SITES[:10]+['mix_routed','scaled_routed','add_routed']),
             '不能定位为共享分支规约问题')
        for k in ('shared_gate_out','mix_shared','scaled_shared','add_shared'):
            need(table[k]==table['ar0_out'],'共享结果在合并前改变')
        need(all(table[k]==table['add_out'] for k in SITES[19:25]),'合并结果偏移')
        first=next((k for k in SITES if table[k][0]),'none')
        yield (run,pieces,len(table),total,first,*(table[k][0] for k in
              ('ar0_out','add_routed','moe_out','layer_out')),*table['ar0_out'][1:4])
    need(seen,'缺少数据')


def read():
    with Path(__file__).with_name('moe_stages.csv').open(encoding='utf-8') as f:
        return list(csv.DictReader(f))


if __name__=='__main__':
    out=csv.writer(sys.stdout,lineterminator='\n')
    out.writerow(HEADER)
    out.writerows(list(stats(read())))
