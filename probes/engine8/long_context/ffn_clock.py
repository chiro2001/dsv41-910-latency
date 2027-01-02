"""在每帧选定的一路上，分别核对主干四十层及八个抽样层的互斥区间。"""
import csv
from statistics import mean
import sys

from layer_clock import SAMPLES, TICKS_PER_US
from split_sweep import read


PARTS = ('ffn moe router routed shard select expert dispatch up down combine restore '
         'shared shared_mlp shared_wait shared_reduce merge final').split()
KEYS = 'variant sessions frame markers body all_ffn sample_ffn'.split()
HEADER = 'variant sessions region frames layers mean_us p95_us'.split()


def report(rows, variants=('serial', 'side')):
    table = {}
    for r in rows:
        name = r['variant']
        key = name, r['sessions'], r['frame']
        if key in table or set(r) != set(KEYS+PARTS):
            raise ValueError('重复记录或指标有误')
        if any(type(v) is not int or v < 0 for k, v in r.items() if k != 'variant'):
            raise ValueError('计数需为非负整数')
        if not (r['body'] > r['all_ffn'] > r['sample_ffn'] > 0 and
                r['sample_ffn'] == sum(r[k] for k in PARTS)):
            raise ValueError('分段计数不守恒')
        if min(r[k] for k in PARTS if k not in ('shared_wait', 'shared_mlp')) <= 0:
            raise ValueError('必需的主流指标未记录')
        if name == 'serial' and (r['shared_wait'] or not r['shared_mlp']):
            raise ValueError('串行共享专家区间异常')
        if name == 'side' and (r['shared_mlp'] or not r['shared_wait']):
            raise ValueError('旁流计算不应重复计入主流')
        table[key] = r
    sizes = (1, 2, 4, 8)
    frames = range(2, 34)
    if set(table) != {(v, b, i) for v in variants for b in sizes for i in frames}:
        raise ValueError('帧、方案或会话档不完整')
    for name in variants:
        for b in sizes:
            group = [table[name, b, i] for i in frames]
            if len({r['markers'] for r in group}) != 1 or not 160 < group[0]['markers'] <= 768:
                raise ValueError('事件个数无效')
            for key in ['body', 'all_ffn', 'sample_ffn'] + PARTS:
                # 前两项是四十层合计。其余按每帧八层平均值统计。
                full = key in ('body', 'all_ffn')
                if not any(r[key] for r in group):
                    continue
                scale = TICKS_PER_US * (1 if full else len(SAMPLES))
                values = [r[key]/scale for r in group]
                yield [name, b, key, len(group), 40 if full else len(SAMPLES),
                       round(mean(values), 4), round(sorted(values)[30], 4)]


if __name__ == '__main__':
    summary = list(report(read('ffn_ticks.csv', KEYS+PARTS)))
    out = csv.writer(sys.stdout, lineterminator='\n')
    out.writerow(HEADER)
    out.writerows(summary)
