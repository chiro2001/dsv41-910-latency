"""对照真实 128K 单流原生引擎与本地专家替换。诊断请求只保留覆盖与计数。"""
import csv
from math import isfinite
import sys

from memory import ROOT

CASES = ((128, 0, 64), (131072, 0, 256), (131072, 130944, 256), (131072, 130944, 256))
MODES = ('native', 'check', 'audit', 'on')
TIMING = ('decode_ms', 'ttft_ms', 'elapsed_ms')
SPEC = ('drafts', 'proposed', 'verified', 'accepted')
TRACE = ('target_executions', 'draft_executions')
COUNTS = ('target_rows', 'draft_rows')
HEADER = ('cache', 'requests', 'native_decode_ms', 'on_decode_ms', 'native_tps',
          'on_tps', 'speedup', 'native_tpot_max_ms', 'on_tpot_max_ms')


def read():
    with (ROOT / 'mc2_calls.csv').open(newline='') as f:
        for row in csv.DictReader(f):
            yield {k: None if v == '' else v if k == 'mode' else float(v) if k in TIMING
                   else int(v) for k, v in row.items()}


def check(r):
    mode, i = r['mode'], r['case']
    if (mode not in MODES or not 0 <= i < len(CASES) or r['limit'] != 1048576
            or (r['input'], r['cached'], r['output']) != CASES[i]
            or r['ranks'] != 8 or r['preemptions'] or r['matched'] != 1):
        raise ValueError('请求形状、输出或缓存对照不符')
    if not (0 < r['drafts'] and 0 <= r['accepted'] <= r['verified']
            <= r['proposed'] == 5*r['drafts']):
        raise ValueError('投机计数错误')
    if mode == 'native':
        if r['target_layers'] or r['draft_layers']:
            raise ValueError('原生对照不得替换专家')
    elif r['target_layers'] != 40 or r['draft_layers'] != 3 or r['fallbacks']:
        raise ValueError('捕获不全或发生回退')
    watched = mode in ('audit', 'check') or (mode == 'on' and i == 0)
    if watched:
        if not all(r[k] is not None and r[k] >= 2 for k in TRACE):
            raise ValueError('无执行证据')
    elif any(r[k] is not None for k in TRACE):
        raise ValueError('计时不应含图回放观察器')
    if mode == 'check':
        for key, executions, per_frame in zip(COUNTS, TRACE, (40*6*6, 3*5*3)):
            if r[key] != per_frame * r[executions] or r['errors'] != 0:
                raise ValueError('有效行数或位差异常')
    elif any(r[k] is not None for k in (*COUNTS, 'errors')):
        raise ValueError('双算结果混入非校验模式')
    if mode in ('native', 'on') and i:
        if (not all(r[k] is not None and isfinite(r[k]) and r[k] > 0 for k in TIMING)
                or r['decode_ms'] + r['ttft_ms'] > r['elapsed_ms'] + 1):
            raise ValueError('请求计时边界错误')
    elif any(r[k] is not None for k in TIMING):
        raise ValueError('热身或诊断不得用于计时')


def compare(entries):
    data = {}
    runs = {}
    for r in entries:
        check(r)
        mode, i = r['mode'], r['case']
        if (mode, i) in data or runs.setdefault(mode, r['run']) != r['run']:
            raise ValueError('重复请求或混合运行')
        data[mode, i] = r
    if len(data) != len(MODES)*len(CASES) or len(set(runs.values())) != len(MODES):
        raise ValueError('缺少独立运行')
    for i in range(len(CASES)):
        if len({tuple(data[mode, i][k] for k in SPEC) for mode in MODES}) != 1:
            raise ValueError('投机轨迹未配对')
        # 仅适用于这里的单流完整图。主模型包含末次边界，
        # 校验计数还会看到一次初始草稿，主机观察器只数 T6/K5。
        steps = data['native', i]['drafts'] + 1
        for mode in ('check', 'audit', 'on'):
            if mode == 'on' and i:
                continue
            r = data[mode, i]
            if (r['target_executions'] != steps or
                    r['draft_executions'] != steps + int(mode == 'check')):
                raise ValueError('单流图回放次数不符')
    for cache, indices in (('cold', (1,)), ('warm', (2, 3))):
        a, b = [[data[mode, i]['decode_ms'] for i in indices] for mode in ('native', 'on')]
        u, v = sum(a)/len(a), sum(b)/len(b)
        values = (u, v, 255000/u, 255000/v, u/v, max(a)/255, max(b)/255)
        yield (cache, len(indices), *(round(x, 6) for x in values))


if __name__ == '__main__':
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow(HEADER)
    writer.writerows(compare(read()))
