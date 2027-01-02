"""每次装载内对照两个主模型图，区分实际切换和保持原图的控制调用。"""
import csv
from statistics import mean, median
import sys

from split_sweep import read

ORDER = (0, 1, 1, 0, 1, 0, 0, 1)
SIZES = (1, 2)
CASES = (1, 2, 2, 1)*4
FIELDS = ('case sessions arm matched select_ns frames span_sum_ns span_p95_ns '
          'target_sum_ns emit_sum_ns').split()
COLUMNS = 'sessions metric a_ms b_ms abba_saved_ms baab_saved_ms'.split()


def compare(rows):
    events = list(rows)
    if [r['case'] for r in events] != list(range(29)):
        raise ValueError('对照批次缺失或重复')
    sizes = (1, 1, 1, 1, 8, 1, 2, 4, 8, 8, 4, 2, 1, *CASES)
    by_size = {b: [] for b in SIZES}
    for r, b in zip(events, sizes, strict=True):
        i = r['case']
        arm = int(i >= 9) if i < 13 else ORDER[(i-13)//2]
        if (set(r) != set(FIELDS) or any(type(v) is not int or v < 0 for v in r.values())
                or r['sessions'] != b or r['arm'] != arm or r['matched'] != b or not r['select_ns']):
            raise ValueError('图选择、配对或选择耗时有误')
        frames, span, high, target, emit = [r[k] for k in FIELDS[-5:]]
        if i < 13:
            if any((frames, span, high, target, emit)):
                raise ValueError('前十三批不计入交错样本')
            continue
        if (frames != {1: 45, 2: 44}[b] or not 0 < target < span or
                not 0 < high <= span or not emit):
            raise ValueError('全员帧数或计时有误')
        by_size[b].append((span/frames, high, target/frames, emit/(frames-1)))

    def ms(x):
        return round(x/1e6, 6)

    for b, group in by_size.items():
        for metric, values in zip(('span', 'p95', 'target', 'emit'), zip(*group), strict=True):
            def avg(side, start, stop):
                return mean(values[i] for i in range(start, stop) if ORDER[i] == side)
            yield [b, metric, ms(avg(0, 0, 8)), ms(avg(1, 0, 8)),
                   *(ms(avg(0, i, i+4)-avg(1, i, i+4)) for i in (0, 4))]
    # 选择函数在每次调用时都同步。把发生切换与未切换的成本分开。
    previous = 0
    times = [[], []]
    for row in events:
        times[int(previous != row['arm'])].append(row['select_ns'])
        previous = row['arm']
    if [len(x) for x in times] != [22, 7]:
        raise ValueError('切换次数异常')
    yield [0, 'select_median', *(ms(median(x)) for x in times), '', '']


if __name__ == '__main__':
    name, = sys.argv[1:]
    if name != 'same':
        raise ValueError('未知的双图方案')
    data = list(compare(read('graph_pair_' + name + '.csv', FIELDS)))
    out = csv.writer(sys.stdout, lineterminator='\n')
    out.writerow(COLUMNS)
    out.writerows(data)
