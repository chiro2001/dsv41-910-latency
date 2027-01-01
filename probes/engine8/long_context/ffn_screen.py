"""从同一实例已核验的前缀重算筛选差额，保留未通过整轮验收的标记。"""
import csv
from math import isfinite
from pathlib import Path
from statistics import mean
import sys


ORDER = ('baseline', 'local', 'overlap', 'single')
FIELDS = 'length batch output drafts proposed verified accepted'.split()


def read():
    with Path(__file__).with_suffix('.csv').open(encoding='utf-8') as source:
        return list(csv.DictReader(source))


def screen(rows):
    if len(rows) != 2 * len(ORDER):
        raise ValueError('正反序不完整')
    times = {arm: [] for arm in ORDER}
    counts = set()
    for i, (row, arm) in enumerate(zip(rows, ORDER + ORDER[::-1]), 15):
        if (int(row['run']), row['status'], int(row['case']), row['arm']) != (3160, 'partial', i, arm):
            raise ValueError('运行状态、批号或顺序不符')
        seconds = float(row['seconds'])
        if not (isfinite(seconds) and seconds > 0):
            raise ValueError('耗时异常')
        times[arm].append(seconds)
        counts.add(tuple(int(row[k]) for k in FIELDS))
    if len(counts) != 1:
        raise ValueError('请求形状或投机计数不一致')
    length, batch, output, drafts, proposed, verified, accepted = counts.pop()
    if ((length, batch, output) != (131072, 1, 256) or
            not (0 < drafts * 5 == proposed == verified and 0 <= accepted <= verified)):
        raise ValueError('请求形状或投机计数异常')
    for arm in ORDER[2:]:
        saved = [(x-y)*1000 for x, y in zip(times['local'], times[arm], strict=True)]
        yield ['partial', arm, round(mean(times[arm]), 6), *(round(t, 3) for t in saved),
               round(mean(saved), 3), round(mean(times['local']) / mean(times[arm]), 6)]


if __name__ == '__main__':
    w = csv.writer(sys.stdout, lineterminator='\n')
    w.writerow('status arm seconds fwd_saved_ms rev_saved_ms saved_ms vs_local'.split())
    w.writerows(screen(read()))
