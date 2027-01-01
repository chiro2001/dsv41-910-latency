"""按输入长度和并发数汇总统一入队、清空缓存后的原生引擎调用。"""
from collections import defaultdict
import csv
import sys

import emission
import native

LENGTHS = (131072, 524288)
SOURCES = {1: 3073, 2: 3073, 4: 3073, 8: 3069}


def cell(call, requests, bursts):
    if (call['input'] not in LENGTHS or call['output'] != 256 or call['reset'] != 1
            or call['temperature'] != 1 or call['preemptions'] != 0
            or any(r['cached'] != 0 for r in requests)):
        raise ValueError('not a clean cold call')
    measured = emission.check_window(call, requests, bursts)
    ttft = [r['ttft_ms'] / 1000 for r in requests]
    return (call['run'], call['case'], call['input'], call['sessions'],
            round(min(ttft), 4), round(max(ttft), 4), round(call['elapsed_s'], 4),
            round(measured['complete_tps'], 4), round(measured['overlap_s'], 4),
            bursts['all_active'], bursts['deliveries'], call['drafts'],
            call['verified'], call['accepted'], bursts['stable_intervals'])


def matrix():
    spec = dict(limit=525440, chunk=2048, max_sessions=8, prefix=1, bounded=1,
                utilization=.94, groups=13)
    runs = set(SOURCES.values())
    devices = defaultdict(list)
    for r in native.rows('devices'):
        if r['run'] in runs:
            devices[r['run']].append(r)
    for run in runs:
        native.device_summary(devices[run])
        if any(r[k] != v for r in devices[run] for k, v in spec.items()):
            raise ValueError('incompatible engine settings')

    data, prompts = {}, {}
    for c, requests, bursts in emission.measurements():
        length, b = c['input'], c['sessions']
        if c['run'] not in runs or length not in LENGTHS or c['reset'] is None:
            continue
        if (length, b) in data:
            raise ValueError('duplicate measurements')
        if SOURCES.get(b) != c['run']:
            raise ValueError('unexpected cold source')
        data[length, b] = cell(c, requests, bursts)
        for r in requests:
            p = length, r['session']
            if prompts.setdefault(p, r['prompt_id']) != r['prompt_id']:
                raise ValueError('session input changed across batches')
    if set(data) != {(n, b) for n in LENGTHS for b in SOURCES}:
        raise ValueError('incomplete cold matrix')
    yield ('run', 'case', 'input', 'sessions', 'min_ttft_s', 'max_ttft_s', 'generate_s',
           'aggregate_output_tps', 'common_decode_s', 'all_active_deliveries', 'deliveries',
           'drafts', 'verified', 'accepted', 'stable_intervals')
    for k in sorted(data):
        yield data[k]


if __name__ == '__main__':
    csv.writer(sys.stdout, lineterminator='\n').writerows(matrix())
