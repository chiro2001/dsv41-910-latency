"""核对原生 MC2 派发后的有效行和八路独立回放，按区间最慢一路汇总。"""
from collections import defaultdict
import csv
import math
from statistics import median
import sys

from expert_tiles import DIMS, WIDTH
from expert_time import ORDER
from memory import ROOT

KEY = ('run', 'case', 'sessions', 'local_experts')
RESULT = (*KEY, 'bf16_elements', 'native_ms', 'candidate_ms', 'native_p95_ms',
          'candidate_p95_ms', 'speedup', 'saved_ms', 'faster_quartets')


def read(name):
    with (ROOT / f'mc2_{name}.csv').open(newline='') as f:
        for row in csv.DictReader(f):
            yield {k: float(x) if k.endswith('_ms') else int(x) for k, x in row.items()}


def validate(r):
    b, e = r['sessions'], r['local_experts']
    if b not in (1, 2, 4, 8) or e not in DIMS:
        raise ValueError('专家形状未知')
    t, k = DIMS[e]
    layers = 40 if e == 48 else 3
    routed = t * b * k
    if (r['ranks'] != 8 or r['layers'] != layers or r['frames'] != 2
            or r['replays'] < 3 or r['route_match'] != 1 or r['request_match'] != 1
            or r['native_errors'] or r['candidate_errors']
            or r['elements'] != routed * layers * WIDTH):
        raise ValueError('缺层、路由、请求或位差核验失败')
    if not (math.ceil(routed/8) * layers <= r['sum_layer_max_rows']
            <= min(routed, r['capacity']) * layers and 0 < r['capacity'] <= 512):
        raise ValueError('接收槽与逐层峰值不符')
    if ((r['input'], r['output']) not in ((128, 64), (131072, 256))
            or r['cached'] not in (0, r['input']-128)
            or r['timed'] not in (0, 1)
            or (r['timed'] and r['cached'] != 130944)):
        raise ValueError('计时只允许通过检查的 128K 热请求')


def reduce_blocks(points):
    points = sorted(points, key=lambda r: r['order'])
    if ([r['order'] for r in points] != list(range(len(ORDER)))
            or tuple(r['candidate'] for r in points) != ORDER):
        raise ValueError('交错次序错误')
    for r in points:
        if (r['ranks'] != 8 or r['repeats'] != 4 or not math.isfinite(r['max_ms'])
                or not 0 < r['min_ms'] <= r['median_ms'] <= r['max_ms']):
            raise ValueError('独立回放区间无效')
    x = [r['max_ms'] for r in points]
    pair = [sorted(v for v, arm in zip(x, ORDER) if arm == a) for a in (0, 1)]
    u, v = map(median, pair)
    p, q = [group[math.ceil(.95 * len(group))-1] for group in pair]
    wins = sum(sum(x[j] * (1 if ORDER[j] else -1) for j in range(i, i+4)) < 0
               for i in range(0, len(x), 4))
    return (*(round(z, 6) for z in (u, v, p, q, u/v, u-v)), wins)


def report(captures, blocks):
    timed = {}
    pairs = defaultdict(dict)
    for row in captures:
        validate(row)
        key = tuple(row[k] for k in KEY)
        group = pairs[key[:2]]
        if key[-1] in group:
            raise ValueError('重复采集')
        group[key[-1]] = row
        if row['timed']:
            timed[key] = row['elements']
    for group in pairs.values():
        if set(group) != set(DIMS) or any(group[16][k] != group[48][k]
                for k in ('sessions', 'input', 'output', 'cached', 'timed')):
            raise ValueError('主模型与草稿不配对')
    times = defaultdict(list)
    for row in blocks:
        times[tuple(row[k] for k in KEY)].append(row)
    if not timed or set(timed) != set(times):
        raise ValueError('计时记录缺失或多余')
    for key in sorted(timed):
        yield (*key, timed[key], *reduce_blocks(times[key]))


if __name__ == '__main__':
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow(RESULT)
    writer.writerows(report(read('captures'), read('blocks')))
