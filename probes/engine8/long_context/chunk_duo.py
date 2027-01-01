"""复核同实例两会话冷请求的调度覆盖、图回放与完整请求指标。"""
from collections import defaultdict
from itertools import chain
from math import isfinite
from pathlib import Path
from statistics import mean, median
import csv
import sys

META = ('run case input workers exact logical active big full_small seven frames plays capture '
        'checked_exits different c2_big c2_small ref_big ref_small bursts drafts proposed verified accepted '
        'free_mib peak_ratio').split()
TIMES = 'elapsed_s first1_ms first2_ms tpot1_ms tpot2_ms common_ms'.split()
OUTPUT = ('run input big full_small seven native_s candidate_s native_tps tps ratio forward reverse gap_ms '
          'native_ttft50_ms ttft50_ms native_ttft95_ms ttft95_ms native_tpot95_ms tpot95_ms '
          'common_ms peak_ratio free_mib latency_ok memory_ok').split()


def need(ok, msg):
    if not ok:
        raise ValueError(msg)


def load():
    with Path(__file__).with_suffix('.csv').open(encoding='utf-8') as f:
        return list(csv.DictReader(f))


def parse(src):
    need(list(src) == META + TIMES, '字段漂移')
    r = {k: int(src[k]) for k in META if k != 'peak_ratio'}
    i = r['case']
    need(1 <= i <= 8 and r['workers'] == 8 and r['exact'] == 1, '缺路、批次或请求差异')
    r['peak_ratio'] = float(src['peak_ratio'])
    need(0 < r['peak_ratio'] < float('inf'), '峰值异常')
    if i >= 5:
        r.update({k: float(src[k]) for k in TIMES})
        need(all(isfinite(r[k]) and r[k] > 0 for k in TIMES[:-1]) and
             0 <= r['common_ms'] <= min(r['tpot1_ms'], r['tpot2_ms'])*255+.01, '时长或共同窗口无效')
        for j in ('1', '2'):
            need(r['first'+j+'_ms'] + 255*r['tpot'+j+'_ms'] <= r['elapsed_s']*1000+.1, '请求计时不闭合')
    else:
        need(all(src[k] == '' for k in TIMES), '参考、检查和热身禁止报时')
    return r


def compare(group):
    need([x['case'] for x in group] == list(range(1, 9)), '批序不完整')
    fixed = 'run input logical seven bursts drafts proposed verified accepted peak_ratio free_mib'.split()
    need(len({tuple(x[k] for k in fixed) for x in group}) == 1, '跨批负载或返回计数变化')
    r = group[2]
    length, seven = r['input'], r['seven']
    need(0 < 5*r['drafts'] == r['proposed'] == r['verified'] and 0 <= r['accepted'] <= r['verified']
         and r['bursts'] > 0, '投机计数异常')
    need(length in (131072, 524288) and 2 < seven <= length//2048, '输入或混排数错误')
    full, last = divmod(length-seven*2042, 2048)
    need(last > 0 and r['logical'] > length//2048+seven+full, '末尾或调度缺失')
    if length == 131072:
        need((seven, full, last) == (64, 0, 384), '短尾错误')
    large = length//4096 + max(0, (full-1)//2)
    for x in group:
        i = x['case']
        on = i in (3, 4, 6, 7)
        big = large if on else 0
        small = length//2048+seven+full-2*big
        need((x['big'], x['full_small'], x['active']) == (big, small, x['logical']-big), '大块或小块漏算')
        need((x['c2_big'], x['c2_small']) == (3*big, 3*small if on else 0), '分路覆盖错误')
        need((x['ref_big'], x['ref_small']) == ((6*big, 3*small) if i == 3 else (0, 0)), '原生核验覆盖错误')
        need(x['frames'] == (0 if i in (5, 8) else seven) and x['capture'] == int(i == 3)
             and x['plays'] == ((seven-2 if i == 3 else seven) if on else 0), '七行图覆盖错误')
        need(x['checked_exits'] == (5*seven if i in (2, 3) else 0) and x['different'] == 0,
             '出口缺失或逐位差异')
    a, b, c, d = group[4:]
    def stats(rows):
        first = list(chain.from_iterable((q['first1_ms'], q['first2_ms']) for q in rows))
        return (mean(q['elapsed_s'] for q in rows), median(first), max(first),
                max(max(q['tpot1_ms'], q['tpot2_ms']) for q in rows))
    u, m, h, p = stats([a, d])
    v, n, k, t = stats([b, c])
    values = [u, v, 512/u, 512/v, u/v, a['elapsed_s']/b['elapsed_s'], d['elapsed_s']/c['elapsed_s'],
              1000*(v-u/1.3), m, n, h, k, p, t, min(b['common_ms'], c['common_ms'])]
    return [r['run'], length, large, r['full_small'], seven, *(round(z, 7) for z in values),
            r['peak_ratio'], r['free_mib'], int(n <= 1.05*m and k <= 1.05*h and t <= p),
            int(r['peak_ratio'] <= 1.02 and r['free_mib'] >= 1024)]


def summary(data):
    groups = defaultdict(list)
    for row in data:
        r = parse(row)
        groups[r['run']].append(r)
    need(groups, '无原始统计')
    for group in groups.values():
        yield compare(group)


if __name__ == '__main__':
    out = csv.writer(sys.stdout, lineterminator='\n')
    out.writerow(OUTPUT)
    out.writerows(summary(load()))
