"""筛查合成探针中的缺帧、请求错位、补齐偏差及逐元素差异。"""
import csv
import json
import sys

from qli_mixed import gather_map, need, views
from qli_mixed_probe import CASES, SEED, STYLES, full_view


def summarize(rows,cases=CASES,view=full_view,width=2):
    need(len(rows)==len(cases)*len(STYLES), '样本数量不符')
    for i,(name, ends) in enumerate(cases):
        source = view(ends)
        parts = views(source.cu, ends)
        pitch, order = gather_map(parts)
        need(len(order)==2048 and len(set(order))==2048, '补齐索引')
        pair = rows[2*i:2*i+2]
        for rec,style in zip(pair,STYLES,strict=True):
            need((rec['name'],rec['style'],rec['seed'])==(name,style,SEED), '样本配置或顺序')
            for key in ('cu','ends','keys','residual'):
                need(tuple(rec[key])==getattr(source,key), '请求元数据异常')
            need(rec['pitch']==pitch and rec['rows']==[p.rows for p in parts] and
                 rec['padding']==pitch*8-2048, '通信补齐几何异常')
            need(rec['match'] is True and rec['stable'] is True and rec['unpad'] is True
                 and rec['causal']==[True,True] and rec['differences']==[[0,0]]*3,
                 '索引稳定性、可见性或逐位检查失败')
            need(type(rec['ld_tiles']) is int and type(rec['ld_tail_tiles']) is int
                 and 0<=rec['ld_tail_tiles']<=rec['ld_tiles']<=23, '跨核归并数量异常')
        for field in ('meta_sha256','ld_tiles','ld_tail_tiles'):
            need(pair[0][field]==pair[1][field], '调度不一致')
        yield (name, *ends, *(['']*(width-len(ends))), pitch, pitch*8-2048,
               pair[0]['ld_tiles'],pair[0]['ld_tail_tiles'],len(pair))


if __name__=='__main__':
    with open(sys.argv[1],encoding='utf-8') as f:
        data=list(summarize([json.loads(line) for line in f]))
    w=csv.writer(sys.stdout,lineterminator='\n')
    w.writerow('shape end_1 end_2 pitch pad_rows ld_tiles ld_tail_tiles matched'.split())
    w.writerows(data)
