"""冷请求按入队位置计算首 token 后的实际返回速率。多会话墙钟区间会重叠。"""
import csv
from collections import defaultdict
from math import isfinite
from statistics import mean
import sys

import chunk_duo
import chunk_three
import chunk_time
import paired_screen
from compact_compare import require

HEADER = ('run input sessions position candidate native_decode_ms candidate_decode_ms '
          'native_tps tps change_pct native_tpot95_ms tpot95_ms').split()


def rows():
    one = chunk_time.load()
    list(chunk_time.summary(one))
    for r in one:
        if r['run'] == '3176' and r['elapsed_s']:
            yield (3176, int(r['input']), 1, 1, 'chunk'), r['mode'] == 'baseline', 255*float(r['tpot_ms'])
    three = chunk_three.load()
    list(chunk_three.summary(three))
    for r in three:
        if r['mode'] in ('variant', 'baseline'):
            yield (int(r['run']), int(r['input']), 1, 1, r['variant']), r['mode'] == 'baseline', 255*float(r['tpot_ms'])
    duo = chunk_duo.load()
    list(chunk_duo.summary(duo))
    for r in duo:
        if r['elapsed_s']:
            for j in (1, 2):
                yield (int(r['run']), int(r['input']), 2, j, 'joined'), int(r['case']) in (5, 8), 255*float(r[f'tpot{j}_ms'])
    for key, n, length, b in (('compact', 3129, 131072, 4), ('long', 3151, 524288, 2)):
        reports = list(paired_screen.generate(key))
        require(any(z[:4] == [n, length, b, 'joint'] for z in reports), '缺少已有混排方案核验')
        cases = {r['case']: r['candidate'] for r in paired_screen.load(key+'_runs') if int(r['run']) == n}
        for r in paired_screen.load(key+'_requests'):
            if int(r['run']) == n and cases[r['case']] in ('baseline', 'joint'):
                yield (n, length, b, int(r['position']), 'joint'), cases[r['case']] == 'baseline', float(r['decode_ms'])


def compare(entries):
    grouped = defaultdict(list)
    for (n, length, b, j, label), native, ms in entries:
        require(1 <= j <= b and isfinite(ms) and ms > 0, '请求位置或解码间隔无效')
        grouped[n, length, b, label].append((j, native, ms))
    require(grouped, '没有配对')
    for (n, length, b, label), points in sorted(grouped.items(), key=lambda z: z[0][1:]):
        for j in range(1, b+1):
            bucket = [(x, v) for pos, x, v in points if pos == j]
            require([x for x, _ in bucket] == [True, False, False, True], '缺少正反顺序或返回重复')
            a, x, y, d = [v for _, v in bucket]
            u, v = mean((a, d)), mean((x, y))
            values = (u, v, 255000/u, 255000/v, (u/v-1)*100, max(a, d)/255, max(x, y)/255)
            yield [n, length, b, j, label, *(round(z, 7) for z in values)]


if __name__ == '__main__':
    out = csv.writer(sys.stdout, lineterminator='\n')
    out.writerow(HEADER)
    out.writerows(compare(rows()))
