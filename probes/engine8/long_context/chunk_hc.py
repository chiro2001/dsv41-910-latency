"""对比分段后的首层与原生小块，另核验同输入下原生整块方法的局部影子。"""
import csv
from pathlib import Path
import sys
from chunk_projection import STAGES,check,tile,misses

CHAIN=[*STAGES,'moe_out','layer_out']
SHADOW=('attn_pre_x attn_post attn_comb attn_pre mhc_residual mhc_x mhc_post mhc_comb mhc_pre layer_out').split()
COEFFS={'attn_pre','attn_post','attn_comb','mhc_pre','mhc_post','mhc_comb'}
HEADER='run comparison checks elements_per_rank changed_stages different_coefficients changed_post_stages worst_rows moe_miss16'.split()


def shape(stage):
    if stage in COEFFS:return 'float32',16 if stage.endswith('_comb') else 4
    if stage in ('entry','mhc_residual','ffn_residual','layer_out'):return 'bfloat16',20480
    if stage in ('sparse','rotated','wo_a_in'):return 'bfloat16',4096
    if stage in ('wo_a_out','wo_b_in'):return 'bfloat16',1024
    return 'bfloat16',5120


def compare(rows):
    groups={'chain':[],'shadow':[]}
    ids=set()
    for item in rows:
        raw=dict(item)
        name=raw.pop('comparison')
        check(name in groups,'比较对象')
        r=tile(raw)
        dtype,width=shape(r['stage'])
        check(r['split_ar']==1 and r['path']=='split' and
              (r['type'],r['elements'])==(dtype,4096*width),'方法或形状错误')
        groups[name].append(r)
        ids.add(r['run'])
    check(len(ids)==1,'不同试验混合')
    for name,stages in (('chain',CHAIN),('shadow',SHADOW)):
        records=groups[name]
        check([r['stage'] for r in records]==stages,'检查点不足或乱序')
        changed={r['stage']for r in records if r['changed_copies']}
        miss=tuple(misses(records[-2]))[2] if name=='chain' else ''
        yield (next(iter(ids)),name,len(stages),sum(r['elements']for r in records),
               len(changed),len(changed & COEFFS),len(changed & {'mhc_residual','layer_out'}),
               max(r['rows_max']for r in records),miss)


if __name__=='__main__':
    with Path(__file__).with_suffix('.csv').open(encoding='utf-8') as f:
        data=list(compare(csv.DictReader(f)))
    w=csv.writer(sys.stdout,lineterminator='\n')
    w.writerow(HEADER)
    w.writerows(data)
