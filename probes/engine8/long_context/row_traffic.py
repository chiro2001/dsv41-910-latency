"""重算行号派发的逻辑字节。不含集合通信协议头、计数交换和重传。"""
from pathlib import Path
import sys
import csv

from row_dispatch import N, K, D, S, C, LAYERS, FIELDS


def reduce_rows(records):
    seen=set()
    for r in records:
        run,length,depth=(int(r[k])for k in ('run','input','layers'))
        key=(run,length)
        if key in seen or length not in (8192,131072,524288) or depth!=length//N*LAYERS:
            raise ValueError('输入长度或整块调用数错误')
        seen.add(key)
        if int(r['checked_fields'])!=len(FIELDS) or int(r['mismatches']):
            raise ValueError('双算核对不完整')
        total,local=(int(r[k])for k in ('routed_rows','local_rows'))
        if total!=N*K*depth or not 0<=local<=total:
            raise ValueError('路由守恒条件失败')
        peak=int(r['max_busiest_rows'])
        summed=int(r['sum_busiest_rows'])
        if not (S<=peak<=N*K and (depth-1)*S+peak<=summed<=depth*peak):
            raise ValueError('最忙路统计错误')
        remote=total-local
        # 每个原生槽传 D 个 INT8 激活和一个 FP32 尺度。候选传 C 个 BF16。
        activation=remote*(D+4)
        markers=remote*C*2
        combine=remote*D*2
        yield (run,length,remote,activation,markers,combine,activation-markers,
               round(summed/depth,3),peak,round(peak/S,4))
    if not seen:
        raise ValueError('没有派发记录')


if __name__=='__main__':
    with Path(__file__).with_name('row_counts.csv').open()as f:
        rows=list(reduce_rows(csv.DictReader(f)))
    w=csv.writer(sys.stdout,lineterminator='\n')
    w.writerow('run input remote_rows activation_bytes marker_bytes combine_bytes saved_bytes mean_max_rows max_rows peak_load_ratio'.split())
    w.writerows(rows)
