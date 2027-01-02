"""从分组位差和逐轮交错耗时复算中位收益。"""
import csv
from math import isfinite
from pathlib import Path
from statistics import median
import sys


HERE = Path(__file__).resolve().parent
CHECKS = ['rows', 'tests', 'elements',
          *(k + p for k in ('residual', 'normalized', 'post', 'comb', 'pre')
            for p in ('_first8', '_rest'))]
TIMES = ['rows', 'round', 'native_first', 'native_us', 'dual_us']


def read(name, header):
    with (HERE/name).open(newline='') as f:
        records = csv.reader(f)
        if next(records, None) != header:
            raise ValueError('列名不符')
        return list(records)


def summary(checks, timings):
    if len(checks) != 2 or len(timings) != 32:
        raise ValueError('形状或轮数缺失')
    for i, n in enumerate((10, 12)):
        size = n*25624*65
        if list(map(int, checks[i])) != [n, 65, size] + [0]*10:
            raise ValueError('位差非零或核验覆盖不全')
        old, new = [], []
        for j, row in enumerate(timings[i*16:(i+1)*16]):
            if list(map(int, row[:3])) != [n, j+1, 1-j%2]:
                raise ValueError('行数、轮次或次序变化')
            x, y = map(float, row[3:])
            if not (isfinite(x) and isfinite(y) and min(x, y) > 0):
                raise ValueError('耗时非法')
            old.append(x)
            new.append(y)
        delta = [x-y for x, y in zip(old, new)]
        yield [n, size, *(round(median(a), 6) for a in (old, new, delta)),
               sum(d > 0 for d in delta)]


if __name__ == '__main__':
    rows = list(summary(read('checks.csv', CHECKS), read('timings.csv', TIMES)))
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow(['rows', 'elements', 'native_us', 'dual_us', 'paired_gain_us', 'wins'])
    writer.writerows(rows)
