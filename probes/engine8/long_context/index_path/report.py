"""复算索引投影和稀疏取行的分组耗时，所有模式与本组同轮对照比较。"""
import argparse
import csv
import math
import statistics
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
FIELDS = 'sessions ratio length mode checks high_rows round us'.split()
RESULT = 'op sessions ratio length mode ref rounds median_us p95_us change_pct wins'.split()
BATCHES = (1, 2, 4, 8)
DELTAS = ('sessions ratio length mode old_8k_us batched_8k_us new_us '
          'change_from_old_pct change_from_batched_pct').split()


def load(op):
    with (ROOT / (op + '.csv')).open(newline='') as f:
        reader = csv.reader(f)
        if next(reader, None) != FIELDS:
            raise ValueError('输入列不符')
        yield from reader


def groups(op):
    if op == 'project':
        for b in BATCHES:
            yield (b, 0, 131072), (0, 1, 2), 18
    elif op == 'gather':
        for ratio in (1, 2):
            for b in BATCHES:
                yield (b, ratio, 8192), (0, 1, 2, 5, 6), 30
                for length in (131072, 1048576):
                    yield (b, ratio, length), (1, 2, 3, 4, 5, 6), 30
    else:
        raise ValueError('未知算子')


def report(op, rows):
    samples = {}
    high = {}
    for row in rows:
        if len(row) != len(FIELDS):
            raise ValueError('实测列数不符')
        b, ratio, length, mode, checks, count, step = map(int, row[:-1])
        time = float(row[-1])
        if not math.isfinite(time) or time <= 0:
            raise ValueError('需要有限正耗时')
        group = b, ratio, length
        if op == 'project':
            ok = checks == 24 and count == 0
        else:
            ok = checks == 3 and 0 < count <= b * (1 + 63 + 129 + 510 + 511 + 12 * 512)
        if not ok or high.setdefault(group, count) != count:
            raise ValueError('校验次数或高地址行数不符')
        key = group, mode, step
        if key in samples:
            raise ValueError('重复计时')
        samples[key] = time
    expected = {(g, m, i) for g, modes, n in groups(op)
                for m in modes for i in range(1, n + 1)}
    if samples.keys() != expected:
        raise ValueError('形状、模式或轮次不完整')
    for g, modes, n in groups(op):
        ref = modes[0]
        base = [samples[g, ref, i] for i in range(1, n + 1)]
        for mode in modes:
            times = [samples[g, mode, i] for i in range(1, n + 1)]
            median = statistics.median(times)
            p95 = sorted(times)[math.ceil(n * .95) - 1]
            change = 100 * (median / statistics.median(base) - 1)
            wins = sum(t < v for t, v in zip(times, base))
            yield [op, *g, mode, ref, n, round(median, 6), round(p95, 6), round(change, 3), wins]


def compare(rows):
    times = {tuple(r[1:5]): r[7] for r in report('gather', rows)}
    for b in BATCHES:
        for ratio in (1, 2):
            old = times[b, ratio, 8192, 0]
            short = times[b, ratio, 8192, 5]
            # 128K 和 1M 沿用同一组形状分支，不逐轮挑最短时间。
            mode = 5 if b <= 2 else 4
            for length in (131072, 1048576):
                new = times[b, ratio, length, mode]
                yield [b, ratio, length, mode, old, short, new,
                       round(100 * (new / old - 1), 3), round(100 * (new / short - 1), 3)]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--delta', action='store_true', help='用固定分支对比原版和批量版短档')
    args = parser.parse_args()
    writer = csv.writer(sys.stdout, lineterminator='\n')
    if args.delta:
        writer.writerow(DELTAS)
        writer.writerows(compare(load('gather')))
    else:
        writer.writerow(RESULT)
        for name in ('project', 'gather'):
            writer.writerows(report(name, load(name)))
