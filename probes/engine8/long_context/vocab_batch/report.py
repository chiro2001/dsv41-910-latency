"""按真实的权重分片和四组输入汇总投影结果。只为全部通过的分支给出时延。"""
import argparse
import csv
from pathlib import Path
import statistics
import math


def require(condition, message):
    if not condition:
        raise ValueError(message)


def plans(rows, batch):
    require(rows in (5, 6) and batch in (1, 2, 4, 8), '不支持的输入')
    yield 'native'
    yield 'full'
    if batch == 8:
        yield 'halfk'
    if batch > 1:
        yield 'split'


def tile(rows, batch, plan):
    """返回 M、K 每次搬运量、K 每次矩阵乘长度、L1 中权重块数。"""
    require(plan in plans(rows, batch) and plan != 'native', '未知调度')
    if plan == 'split' or batch <= 2:
        return 16, 1280, 256, 2
    if batch == 4:
        return 32, 512, 256, 3
    if plan == 'halfk':
        return 48, 128, 128, 2
    return 48, 256, 256, 1


def footprint(rows, batch, plan):
    m, q, d, slots = tile(rows, batch, plan)
    require(5120 % q == q % d == 0 and 256 % d == 0, 'K 不能整分')
    live = rows if plan == 'split' else rows*batch
    require(m - 16 < live <= m, 'M 填充错误')
    # L1 放全部 A 和一个或多个 64 列权重块。L0A/L0B 双缓冲。
    l1 = 2 * (m*5120 + 64*q*slots)
    l0a = 4*m*d
    l0b = 4*64*d
    require(l1 <= 512*1024 and max(l0a,l0b) <= 64*1024, '片上存储超界')
    return l1, l0a, l0b


def summarize(rows):
    found = {}
    for row in rows:
        t, b = int(row['rows']), int(row['batch'])
        branch = row['plan']
        require(branch in plans(t, b), '非法分支')
        if branch != 'native':
            footprint(t, b, branch)
        key = t, b, branch
        require(key not in found, '重复分支')
        total = int(row['elements'])
        require(total == t*b*16160*8*4, '输入覆盖不足')
        diff = int(row['bit_diffs'])
        require(0 <= diff <= total, '位差数不合法')
        durations = [float(row[f'us{i}']) for i in range(1, 13) if row[f'us{i}']]
        if diff:
            require(branch != 'native' and not durations, '位差分支不得计时')
            found[key] = diff, None
        else:
            require(len(durations) == 12 and all(math.isfinite(v) and v > 0 for v in durations), '计时不足')
            found[key] = 0, statistics.median(durations)
    matrix = [(t,b) for t in (6,5) for b in (1,2,4,8)]
    require(set(found) == {(t,b,k) for t,b in matrix for k in plans(t,b)}, '缺少形状')
    for t,b in matrix:
        native = found[t,b,'native'][1]
        candidates = [(v,k) for k in plans(t,b) if (v:=found[t,b,k][1]) is not None]
        cost, winner = min(candidates)
        yield t,b,winner,f'{native:.3f}',f'{cost:.3f}',f'{native/cost:.3f}'


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--ordered', action='store_true', help='核对按形状匹配累加顺序后的数据')
    data = 'ordered.csv' if parser.parse_args().ordered else 'samples.csv'
    with Path(__file__).with_name(data).open(newline='', encoding='utf-8') as f:
        print('rows,batch,selected,native_us,selected_us,speedup')
        for result in summarize(csv.DictReader(f)):
            print(*result,sep=',')
