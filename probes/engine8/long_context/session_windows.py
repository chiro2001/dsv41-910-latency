"""双会话首发和末发时钟的整批分解，单位为毫秒。"""
from collections import defaultdict
import csv
from math import isfinite
from statistics import mean
import sys

from compact_compare import require
from long_pair import read, compare as verify_long
from cache_compare import compare as verify_cache

HEADER = ('run input candidate first_ttft_ms first_only_ms between_ms '
          'shared_ms second_only_ms residual_ms total_ms').split()


def divide(row, requests, gap):
    a, b = requests
    require([int(r['position']) for r in requests] == [1, 2], '会话顺序错误')
    t0, t1 = (float(r['ttft_ms']) for r in requests)
    x, y = (float(r['decode_ms']) for r in requests)
    total = 1000 * float(row['elapsed_s'])
    common = float(row['common_ms'])
    require(all(isfinite(v) and v >= 0 for v in (t0,t1,x,y,gap,total,common)), '非法时间')
    # TTFT 分别从各自提交起算，两次首发的相对时间来自同一时钟。
    residual = total - t0 - gap - y
    require(t0 + gap >= t1 - 1e-5 and residual >= -0.001, '入队或整批边界错误')
    shared = max(0., x - gap)
    require(shared <= y and abs(shared - common) < 1e-5, '末发次序或共同窗口不符')
    return t0, min(x, gap), max(0., gap - x), shared, y - shared, residual, total


def windows(points):
    gaps = {}
    for p in points:
        k = p['run'], p['case']
        require(k not in gaps, '重复时钟')
        gaps[k] = int(p['input']), float(p['first_separation_ms'])
    for prefix, check, length, arm in [('cache',verify_cache,131072,'both'),
                                       ('long',verify_long,524288,'joint')]:
        rows = read(prefix + '_runs.csv')
        requests = read(prefix + '_requests.csv')
        require(list(check(rows,requests)), '原始分组未通过复核')
        samples = defaultdict(list)
        for r in requests:
            samples[r['run'],r['case']].append(r)
        groups = defaultdict(list)
        for row in rows:
            name = row['candidate']
            if row['sessions'] != '2' or name not in ('baseline',arm):
                continue
            k = row['run'],row['case']
            require(k in gaps and gaps[k][0] == length, '时钟缺失或长度错误')
            groups[k[0],name].append(divide(row,samples[k],gaps.pop(k)[1]))
        require(len(groups) == 2, '缺少原生或候选组')
        for (run,name),values in groups.items():
            require(len(values) == 2, '正反轮次错误')
            yield run,length,name,*(round(mean(col),6) for col in zip(*values,strict=True))
    require(not gaps, '存在额外时钟')


if __name__ == '__main__':
    results = list(windows(read('first_windows.csv')))
    w = csv.writer(sys.stdout,lineterminator='\n')
    w.writerow(HEADER)
    w.writerows(results)
