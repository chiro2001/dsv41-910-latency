"""复核压紧后的五个出口。帧、行从 1 计数，出口和元素偏移从 0 计数。"""
import csv
from pathlib import Path
import sys

WIDTH = (20480, 4, 5120, 5120, 5120)
COLUMNS = ('run ref case input batch copies frames bursts drafts proposed verified accepted '
           'count0 count1 count2 count3 count4 diff0 diff1 diff2 diff3 diff4 first_frame first_exit first_offset').split()


def load():
    with Path(__file__).with_suffix('.csv').open(encoding='utf-8') as f:
        return list(csv.DictReader(f))


def check(raw):
    if list(raw) != COLUMNS:
        raise ValueError('列变化')
    r = {k: int(v) for k, v in raw.items()}
    if (r['copies'] != 8 or r['input'] not in (131072, 524288) or r['batch'] not in (2, 4, 8)
            or not 0 <= r['ref'] < r['case'] or min(r['frames'], r['bursts'], r['drafts']) <= 0
            or not (0 <= r['accepted'] <= r['verified'] == r['proposed'] == 5*r['drafts'])):
        raise ValueError('检查批范围或计数不合法')
    n = r['frames']
    counts = [r[f'count{i}'] for i in range(5)]
    changes = [r[f'diff{i}'] for i in range(5)]
    if counts != [7*n*w for w in WIDTH] or min(changes) < 0:
        raise ValueError('五个出口的覆盖或差异计数错误')
    f, j, offset = r['first_frame'], r['first_exit'], r['first_offset']
    if any(changes):
        if not (1 <= f <= n and 0 <= j < 5 and 0 <= offset < 7*WIDTH[j] and changes[j]):
            raise ValueError('首差坐标不合法')
        for i, width in enumerate(WIDTH):
            possible = (n-f+int(i >= j))*7*width - (offset if i == j else 0)
            if changes[i] > possible:
                raise ValueError('差异数量超过首差之后的元素总数')
        row, column = divmod(offset, WIDTH[j])
        row += 1
    else:
        if (f, j, offset) != (-1, -1, -1):
            raise ValueError('无差异却有首差坐标')
        row = column = -1
    return [r['run'], r['case'], n, sum(counts), sum(changes), f, j, row, column, int(not any(changes))]


def summary(rows):
    seen = set()
    for raw in rows:
        result = check(raw)
        key = tuple(result[:2])
        if key in seen:
            raise ValueError('检查批重复')
        seen.add(key)
        yield result


if __name__ == '__main__':
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow('run case frames elements_per_rank changed_per_rank first_frame exit row column exits_exact'.split())
    writer.writerows(summary(load()))
