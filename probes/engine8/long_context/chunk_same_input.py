"""重算相同查询、键和页表下整段、分段与局部分片的逐槽差异。"""
import csv
from pathlib import Path
import sys

ROWS, STEP, TOP = 131072, 4096, 512
LAYERS = (2, 8, 14)
PAIRS = ('native_ref', 'local_ref', 'local_native')
CHECKS = ('native_causal', 'ref_causal', 'local_causal', 'shared_ids', 'shared_lengths', 'shared_raw')


def read():
    with Path(__file__).with_suffix('.csv').open(encoding='utf-8') as f:
        return list(csv.DictReader(f))


def need(test, reason):
    if not test:
        raise ValueError(reason)


def summary(records):
    paths = {layer: [] for layer in LAYERS}
    expected = [(a, l) for a in range(0, ROWS, STEP) for l in LAYERS]
    need(len(records) == len(expected), '帧或源层缺失')
    for row, (origin, layer) in zip(records, expected, strict=True):
        r = {k: int(v) for k, v in row.items()}
        need((r['run'], r['copies'], r['origin'], r['layer']) == (3161, 8, origin, layer), '源层覆盖异常')
        need(all(r[k] == 0 for k in CHECKS), '越界、未排序或共享缓冲变化')
        cut, first = r['cut_rows'], r['first_cut']
        need((cut == 0 and first == -1) or
             (0 < cut <= STEP and cut % 4 == 0 and first in range(0, STEP - cut + 1, 4)), '分段覆盖异常')
        n = r['native_ref.raw']
        size, a, b = (r[k] for k in ('changed_rows', 'first_changed', 'last_changed'))
        need((n == size == 0 and a == b == -1) or
             (cut > 0 and first <= a <= b < STEP and 0 < size <= min(cut, b-a+1)
              and size <= n <= size * TOP), '变化行数或槽数异常')
        for pair in PAIRS:
            target = 0 if pair == 'local_ref' else n
            need(r[pair+'.raw'] == r[pair+'.visible_slots'] == target, '原始或可见槽位不符')
            need(r[pair+'.ordered'] == r[pair+'.lengths'] == 0, '消费顺序或有效长度发生变化')
        paths[layer].append((origin, cut, first, n, size, a))
    for layer, calls in paths.items():
        positions = [x[0] + x[2] for x in calls if x[1]]
        actual = [x[0] + x[5] for x in calls if x[3]]
        yield [layer, len(calls), sum(x[1] for x in calls), min(positions, default=-1),
               len(actual), sum(x[4] for x in calls), sum(x[3] for x in calls),
               min(actual, default=-1), 0, 0]


if __name__ == '__main__':
    w = csv.writer(sys.stdout, lineterminator='\n')
    w.writerow('layer calls cut_rows first_cut changed_calls changed_rows raw_slots first_raw ordered lengths'.split())
    w.writerows(summary(read()))
