"""按运行和调用编号核对统一入队的共同输出窗口。"""
from collections import defaultdict
import csv
import math

import native
from memory import ROOT


def rows():
    with (ROOT / 'emission.csv').open(newline='') as f:
        for r in csv.DictReader(f):
            yield {k: None if v == '' else float(v) if '.' in v else int(v)
                   for k, v in r.items()}


def validate(r):
    if any(v is None for k, v in r.items() if k not in ('interval_p95_ms', 'stable_tps')):
        raise ValueError('missing output statistics')
    n, deliveries = r['sessions'], r['deliveries']
    all_active = r['all_active']
    count = r['stable_intervals']
    # 每个非全体返回至多隔开两段全体返回。每路首次返回的一个 token 不计入间隔。
    if (n not in (1, 2, 4, 8) or deliveries < 1 or not 0 <= all_active <= deliveries
            or not max(0, 2 * all_active - deliveries - 1) <= count <= max(0, all_active - 1)
            or not count * n <= r['stable_tokens'] <= min(count * 6 * n, (r['output'] - 1) * n)
            or (n == 1 and (all_active != deliveries or r['stable_tokens'] != r['output'] - 1))
            or any(r[k] < 0 for k in ('pause_ms', 'enqueue_ms', 'resume_ms'))):
        raise ValueError('inconsistent output batches')
    if not count:
        if r['stable_ms'] != 0 or r['interval_p95_ms'] is not None or r['stable_tps'] is not None:
            raise ValueError('no simultaneous output interval')
    elif (r['interval_p95_ms'] is None or r['stable_tps'] is None
          or not 0 < r['interval_p95_ms'] <= r['stable_ms']
          or not math.isclose(r['stable_tps'], 1000 * r['stable_tokens'] / r['stable_ms'],
                              abs_tol=.0001)):
        raise ValueError('invalid steady interval summary')


def check_window(call, requests, bursts):
    validate(bursts)
    if (any(call[k] != bursts[k] for k in ('run', 'case', 'input', 'output', 'sessions'))
            or any(r[k] != call[k] for r in requests for k in ('run', 'case'))):
        raise ValueError('output windows do not match')
    measured = native.call_summary(call, requests)
    # 请求时间以秒保留七位小数，给求交和间隔累加的舍入留出一微秒。
    overlap_ms = 1000 * measured['overlap_s']
    if ((bursts['stable_intervals'] and not overlap_ms)
            or bursts['stable_ms'] > overlap_ms + .001):
        raise ValueError('simultaneous outputs exceed overlapping decode')
    if call['sessions'] == 1 and abs(bursts['stable_ms'] - overlap_ms) > .001:
        raise ValueError('incomplete single-session output window')
    return measured


def measurements():
    """每个采集共同输出窗口的运行中，调用、请求和窗口必须完整对应。"""
    windows = {}
    for r in rows():
        key = r['run'], r['case']
        if key in windows:
            raise ValueError('duplicate output window')
        windows[key] = r
    runs = {3069, 3070, 3073} | {run for run, _ in windows}
    requests = defaultdict(list)
    for r in native.rows('requests'):
        if r['run'] in runs:
            requests[r['run'], r['case']].append(r)
    for c in native.rows('calls'):
        if c['run'] not in runs:
            continue
        key = c['run'], c['case']
        if key not in windows or key not in requests:
            raise ValueError('missing output window or requests')
        yield c, sorted(requests.pop(key), key=lambda r: r['session']), windows.pop(key)
    if windows or requests:
        raise ValueError('unmatched output windows or requests')


def report():
    groups = defaultdict(list)
    for c, requests, r in measurements():
        check_window(c, requests, r)
        if c['input'] == 128:
            continue
        if c['reset'] == 1:
            if any(x['cached'] != 0 for x in requests):
                raise ValueError('cache hit after reset')
            continue
        if (c['reset'] is not None or c['temperature'] != 1 or c['preemptions'] != 0
                or c['output'] != {8192: 64, 131072: 256, 524288: 256}.get(c['input'])
                or any(x['cached'] != c['input'] - 128 or x['first_offset_s'] != 0
                       for x in requests)):
            raise ValueError('invalid warm call')
        signature = (c['drafts'], c['verified'], c['accepted'],
                     [(x['prompt_id'], x['answer_id']) for x in requests])
        groups[c['run'], c['input'], c['sessions']].append((signature, r))
    for key in sorted(groups):
        pair = groups[key]
        if len(pair) != 2 or pair[0][0] != pair[1][0]:
            raise ValueError('expected two matching warm measurements')
        t = sum(x['stable_ms'] for _, x in pair)
        tokens = sum(x['stable_tokens'] for _, x in pair)
        yield (*key, tokens, round(t, 3), round(tokens * 1000 / t, 2) if t else None)


if __name__ == '__main__':
    print('run input sessions warm_tokens simultaneous_ms observed_tps')
    for line in report():
        print(*line)
