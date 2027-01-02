"""核验八会话图内三层压缩索引。填充行和有效请求分开计数。"""
from collections import defaultdict
import csv
import sys
from memory import ROOT

FIELDS = ('sessions order layer ranks frames live_slots padded_slots short_slots '
          'index_errors length_errors padded_index_diff padded_length_diff '
          'position_errors below_range above_range').split()
OUT = ('sessions order layers frames_per_layer active_rows active_indices '
       'index_errors length_errors padded_rows padded_index_diff padded_length_diff').split()


def read():
    with (ROOT / 'index_graph.csv').open(newline='') as f:
        records = csv.DictReader(f)
        if records.fieldnames != FIELDS:
            raise ValueError('表头有误')
        for r in records:
            yield tuple(int(r[k]) for k in FIELDS)


def summarize(rows):
    groups = defaultdict(dict)
    for row in rows:
        if any(type(v) is not int or v < 0 for v in row):
            raise ValueError('非法计数')
        b, order, layer, ranks, frames, active, pad, short, d, s, dp, sp, pos, low, high = row
        if (layer not in (2, 8, 14) or ranks != 8 or not 0 < frames <= 256
                or active != b*frames or pad != (8-b)*frames or short > pad
                or d > active*3072 or s > active*6 or dp > pad*3072 or sp > pad*6
                or pos or low or high):
            raise ValueError('图覆盖、样本位置或差异计数有误')
        group = groups[b, order]
        if layer in group:
            raise ValueError('重复层号')
        group[layer] = tuple(row)
    if set(groups) != {(5, 1), (6, 1), (7, 1), (8, 1), (8, 2)}:
        raise ValueError('缺少会话形状或重复轮')
    for key, group in sorted(groups.items()):
        if set(group) != {2, 8, 14} or len({v[4:8] for v in group.values()}) != 1:
            raise ValueError('缺少压缩层或层间覆盖不同')
        total = [sum(z) for z in zip(*group.values(), strict=True)]
        yield [*key, 3, group[2][4], total[5]*6, total[5]*3072,
               total[8], total[9], total[6]*6, total[10], total[11]]


if __name__ == '__main__':
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow(OUT)
    writer.writerows(summarize(read()))
