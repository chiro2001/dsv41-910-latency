"""Compare paired offline request batches without counting divergent trajectories."""
from collections import defaultdict
import csv
import sys

from native import report, rows


def groups(requests):
    """Counts of first tokens carrying the same engine timestamp."""
    times = defaultdict(int)
    for request in requests:
        times[request['first_offset_s']] += 1
    return '+'.join(str(times[k]) for k in sorted(times))


def compare(a, b, source, candidate):
    required = ('input', 'sessions', 'output', 'temperature', 'reset')
    if any(a[k] != b[k] for k in required):
        raise ValueError('workloads differ')
    if not len(source) == len(candidate) == a['sessions']:
        raise ValueError('missing requests')
    prompts = ('session', 'prompt_id', 'cached')
    if any(x[k] != y[k] for x, y in zip(source, candidate) for k in prompts):
        raise ValueError('input or prefix mismatch')
    outputs = sum(x['answer_id'] != y['answer_id'] for x, y in zip(source, candidate))
    counters = all(a[k] == b[k] for k in ('drafts', 'draft_tokens', 'verified', 'accepted'))
    grouped = groups(source), groups(candidate)
    def admission_order(batch):
        times = sorted({x['first_offset_s'] for x in batch})
        return [times.index(x['first_offset_s']) for x in batch]

    aligned = (not outputs and counters and admission_order(source) == admission_order(candidate)
               and a['preemptions'] == b['preemptions'] == 0)
    ratio = round(b['elapsed_s'] / a['elapsed_s'], 6) if aligned else None
    return outputs, int(counters), *grouped, ratio


def pairs(before, after):
    report()
    configs = {x['run']: x for x in rows('devices') if x['die'] == 0}
    if any(configs[before][k] != configs[after][k]
           for k in ('limit', 'chunk', 'max_sessions', 'prefix', 'bounded', 'utilization')):
        raise ValueError('incompatible configurations')
    calls = {(c['run'], c['case']): c for c in rows('calls')}
    req = defaultdict(list)
    for r in rows('requests'):
        req[r['run'], r['case']].append(r)
    yield ('baseline', 'candidate', 'case', 'input', 'sessions', 'output',
           'output_differences', 'counts_match', 'baseline_first_groups',
           'candidate_first_groups', 'matched_generate_ratio')
    for run, case in sorted(calls):
        if run != before:
            continue
        a, b = calls[before, case], calls[after, case]
        yield (before, after, case, a['input'], a['sessions'], a['output'],
               *compare(a, b, req[before, case], req[after, case]))


if __name__ == '__main__':
    if len(sys.argv) not in (1, 3):
        raise SystemExit('usage: paired.py [baseline candidate]')
    a, b = map(int, sys.argv[1:]) if len(sys.argv) > 1 else (3066, 3067)
    csv.writer(sys.stdout, lineterminator='\n').writerows(pairs(a, b))
