"""校验单实例 4096 物理容量下两种逻辑预算的覆盖并重算配对。"""
from collections import defaultdict
import csv
from math import isfinite
from pathlib import Path
from statistics import mean, median
import sys

FIELDS = ('run case input mode budget split copies layers c2_calls ref_halves checked_rows '
          'drafts proposed verified accepted bursts exact first_output elapsed_s ttft_ms tpot_ms '
          'peak_ratio free_mib').split()
OUTPUT = ('run input exact first_output native_s candidate_s native_tps candidate_tps ratio '
          'forward reverse gap_ms native_ttft50_ms ttft50_ms native_ttft95_ms ttft95_ms '
          'native_tpot95_ms tpot95_ms peak_ratio free_mib latency_ok').split()
SCHEDULE = ('reference', 'check', 'baseline', 'on', 'on', 'baseline')
TIMES = ('elapsed_s', 'ttft_ms', 'tpot_ms')


def load():
    with Path(__file__).with_suffix('.csv').open(encoding='utf-8') as f:
        return list(csv.DictReader(f))


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def parse(raw):
    require(list(raw) == FIELDS, '字段变化')
    r = {}
    for k, v in raw.items():
        if k == 'mode':
            r[k] = v
        elif k in TIMES or k == 'peak_ratio':
            if k in TIMES and raw['mode'] in ('reference', 'check'):
                require(v == '', '检查批不得报告时延')
                continue
            r[k] = float(v)
            require(isfinite(r[k]) and r[k] > 0, '非有限值或非正时延')
        else:
            r[k] = int(v)
    i = r['case']
    require(1 <= i <= 6 and SCHEDULE[i-1] == r['mode'], '测量顺序错误')
    length = r['input']
    require(length in (131072, 524288) and r['copies'] == 8 and r['split'] in (0, 512), '范围无效')
    require(r['budget'] == (4096 if i in (2, 4, 5) else 2048), '调度预算不符')
    frames = length // 4096 if r['budget'] == 4096 else 0
    calls = 3*frames if r['split'] else 0
    halves = 2*calls if i == 2 else 0
    require((r['layers'], r['c2_calls'], r['ref_halves'], r['checked_rows']) ==
            (20*frames, calls, halves, halves*2048), '覆盖缺失或正式计时含额外调用')
    require(0 < 5*r['drafts'] == r['proposed'] == r['verified'] and
            0 <= r['accepted'] <= r['verified'] and r['bursts'] > 0, '投机计数无效')
    require(r['exact'] in (0, 1) and -1 <= r['first_output'] < 256 and
            (r['first_output'] == -1 or not r['exact']), '首差标记不符')
    if i > 2:
        require(r['ttft_ms'] + 255*r['tpot_ms'] <= r['elapsed_s']*1000 + .1, '请求时长不闭合')
    return r


def compare(group):
    require([r['case'] for r in group] == list(range(1, len(group)+1)) and len(group) in (2, 6),
            '检查或正反顺序不完整')
    fixed = ('run', 'input', 'split', 'peak_ratio', 'free_mib')
    require(len({tuple(r[k] for k in fixed) for r in group}) == 1, '负载、组合或峰值漂移')
    ref, check = group[:2]
    require(ref['exact'] and ref['first_output'] == -1, '控制无效')
    if not check['exact']:
        require(len(group) == 2, '检查未通过却进入了计时')
        return [ref['run'], ref['input'], 0, check['first_output']] + ['']*(len(OUTPUT)-4)
    require(len(group) == 6 and all(r['exact'] for r in group), '缺少成对计时或计时输出漂移')
    for key in ('drafts', 'proposed', 'verified', 'accepted', 'bursts'):
        require(len({r[key] for r in group}) == 1, '发出或计数变化')
    a, b, c, d = group[2:]
    def metrics(pair):
        return (mean(r['elapsed_s'] for r in pair), median(r['ttft_ms'] for r in pair),
                max(r['ttft_ms'] for r in pair), max(r['tpot_ms'] for r in pair))
    u, n50, n95, np = metrics([a, d])
    v, c50, c95, cp = metrics([b, c])
    values = [u, v, 256/u, 256/v, u/v, a['elapsed_s']/b['elapsed_s'], d['elapsed_s']/c['elapsed_s'],
              1000*(v-u/1.3), n50, c50, n95, c95, np, cp]
    return [ref['run'], ref['input'], 1, -1, *(round(z, 7) for z in values),
            ref['peak_ratio'], ref['free_mib'], int(c50 <= n50*1.05 and c95 <= n95*1.05 and cp <= np)]


def summary(rows):
    groups = defaultdict(list)
    for row in rows:
        r = parse(row)
        groups[r['run']].append(r)
    require(groups, '没有记录')
    for group in groups.values():
        yield compare(group)


if __name__ == '__main__':
    out = csv.writer(sys.stdout, lineterminator='\n')
    out.writerow(OUTPUT)
    out.writerows(summary(load()))
