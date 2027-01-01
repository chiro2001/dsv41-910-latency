"""同一实例内分别复算两组正反顺序，第三方案相对于第二方案按同向配对。"""
import csv
from collections import defaultdict
from pathlib import Path
import sys

import chunk_time as pair

EXTRA = ('variant', 'calls', 'ref_calls', 'parts', 'merges')
FIELDS = [*pair.FIELDS, *EXTRA]
SCHEDULE = ('reference', 'check', 'check_variant', 'baseline', 'on', 'variant', 'variant', 'on', 'baseline')
OUTPUT = ['variant', *pair.OUTPUT, 'plain_s', 'plain_ratio', 'increment', 'saved_forward_ms', 'saved_reverse_ms',
          'memory_ok']


def load():
    with Path(__file__).with_suffix('.csv').open(encoding='utf-8') as f:
        return list(csv.DictReader(f))


def validate(group):
    pair.require([int(r['case']) for r in group] == list(range(1, 10)) and
                 tuple(r['mode'] for r in group) == SCHEDULE, '三组顺序或检查缺失')
    variant = group[0]['variant']
    pair.require(variant in ('side', 'stripe'), '未识别的方案')
    for i, r in enumerate(group, 1):
        pair.require(r['variant'] == variant and int(r['exact']) == 1 and int(r['split']) == 512,
                     '方案变化、未对齐或索引分片变化')
        total = int(r['input']) // 4096 * 20 if i in (3, 6, 7) else 0
        pair.require(tuple(int(r[k]) for k in EXTRA[1:]) ==
                     (total, total if i == 3 else 0, 2*total, total*(1 if variant == 'side' else 2)),
                     '候选重复、遗漏、参考计算混入计时或对照受污染')

    def compare(cases):
        entries = []
        for j, src in enumerate(cases, 1):
            row = {k: group[src-1][k] for k in pair.FIELDS}
            row.update(case=j, mode=pair.SCHEDULE[j-1])
            entries.append(pair.parse(row))
        return dict(zip(pair.OUTPUT, pair.compare(entries), strict=True))

    plain = compare((1, 2, 4, 5, 8, 9))
    advanced = compare((1, 3, 4, 6, 7, 9))
    a, b, c, d = (float(r['elapsed_s']) for r in group[4:8])
    return [variant, *advanced.values(), plain['candidate_s'], plain['ratio'],
            round((a+d)/(b+c), 7), round(1000*(a-b), 6), round(1000*(d-c), 6),
            int(0 < advanced['peak_ratio'] <= 1.02 and advanced['free_mib'] >= 1024)]


def summary(rows):
    groups = defaultdict(list)
    runs = {}
    for r in rows:
        pair.require(list(r) == FIELDS, '字段不符')
        fixed = tuple(r[k] for k in ('peak_ratio', 'free_mib'))
        pair.require(runs.setdefault(r['run'], fixed) == fixed, '同一实例峰值或余量不同')
        groups[r['run'], r['variant']].append(r)
    pair.require(groups, '没有记录')
    for group in groups.values():
        yield validate(group)


if __name__ == '__main__':
    out = csv.writer(sys.stdout, lineterminator='\n')
    out.writerow(OUTPUT)
    out.writerows(summary(load()))
