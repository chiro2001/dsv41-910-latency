"""Recompute real-weight offline engine diagnostics. No normalized TPS estimates."""
import csv
import math
from collections import defaultdict
from memory import GIB, ROOT
from geometry import BASE, PAIR


def rows(name):
    with (ROOT / f'native_{name}.csv').open(newline='') as f:
        for r in csv.DictReader(f):
            yield {k: None if v == '' else float(v) if '.' in v else int(v)
                   for k, v in r.items()}


def device_summary(group):
    if sorted(x['die'] for x in group) != list(range(8)):
        raise ValueError('expected one record per rank')
    for k in ('run', 'limit', 'chunk', 'max_sessions', 'prefix', 'bounded',
              'utilization', 'constructor_s', 'groups', 'blocks', 'reported_tokens', 'ticks'):
        if len({r[k] for r in group}) != 1:
            raise ValueError(f'inconsistent field {k}')
    a = group[0]
    plan = {13: BASE, 26: PAIR}.get(a['groups'])
    if plan is None:
        raise ValueError('unknown group layout')
    for r in group:
        if (not 0 < r['utilization'] <= 1
                or not 0 < r['worker_load_s'] < r['constructor_s']
                or not 0 < r['peak_allocated'] <= r['peak_reserved']
                or not 0 < r['process_bytes'] <= 64 * GIB
                or not 0 <= r['free_mib'] <= 65536 or r['ticks'] < 100
                or r['pool_bytes'] != r['blocks'] * plan.pages):
            raise ValueError('invalid memory or startup snapshot')
    per_session = plan.demand(a['limit'], a['chunk'])
    estimated = a['limit'] * a['blocks'] // per_session
    return dict(run=a['run'], limit=a['limit'], max_sessions=a['max_sessions'],
                constructor_s=a['constructor_s'], pool_gib=a['pool_bytes'] / GIB,
                process_gib=max(r['process_bytes'] for r in group) / GIB,
                free_mib=min(r['free_mib'] for r in group),
                capacity=a['blocks'] / per_session,
                estimate_delta=estimated - a['reported_tokens'])


def call_summary(call, requests):
    b = call['sessions']
    n = call['output']
    if (b not in (1, 2, 4, 8) or n < 2 or call['input'] <= 0
            or sorted(r['session'] for r in requests) != list(range(b))
            or len({r['prompt_id'] for r in requests}) != b):
        raise ValueError('incomplete or duplicated requests')
    if (call['drafts'] < 1 or call['draft_tokens'] != 5 * call['drafts']
            or not 0 <= call['accepted'] <= call['verified'] <= call['draft_tokens']):
        raise ValueError('inconsistent DSpark counters')
    if not math.isfinite(call['elapsed_s']) or call['elapsed_s'] <= 0:
        raise ValueError('invalid batch time')
    for r in requests:
        if (not 0 < r['ttft_ms'] <= 1000 * call['elapsed_s'] + 1
                or not 0 < r['decode_s'] <= call['elapsed_s']
                or not 0 <= r['first_offset_s'] <= call['elapsed_s']
                or (r['cached'] is not None and not 0 <= r['cached'] <= call['input'])):
            raise ValueError('invalid request times or cache use')
    starts = [r['first_offset_s'] for r in requests]
    ends = [r['first_offset_s'] + r['decode_s'] for r in requests]
    if min(starts) != 0 or max(ends) > call['elapsed_s'] + .001:
        raise ValueError('invalid time origin or duration')
    return dict(run=call['run'], case=call['case'], input=call['input'], sessions=b,
                generate_s=call['elapsed_s'], complete_tps=b * n / call['elapsed_s'],
                decode_window_tps=b * (n - 1) / max(ends),
                overlap_s=max(0., min(ends) - max(starts)),
                max_ttft_ms=max(r['ttft_ms'] for r in requests))


def report():
    devices, requests = defaultdict(list), defaultdict(list)
    for r in rows('devices'):
        devices[r['run']].append(r)
    for r in rows('requests'):
        requests[r['run'], r['case']].append(r)
    runs = {key: device_summary(value) for key, value in devices.items()}
    batches = []
    for c in rows('calls'):
        key = c['run'], c['case']
        run = runs[c['run']]
        if (key not in requests or c['sessions'] > run['max_sessions']
                or c['input'] + c['output'] + 6 > run['limit']):
            raise ValueError('invalid batch or missing requests')
        batches.append(call_summary(c, requests.pop(key)))
    if requests or not runs or set(runs) != {c['run'] for c in batches}:
        raise ValueError('unmatched records')
    return [*runs.values(), *batches]


if __name__ == '__main__':
    for line in report():
        print(' '.join(f'{k}={round(v, 4)}' for k, v in line.items()))
