"""How much time must disappear if only simultaneous decode intervals change?"""
from collections import defaultdict
import csv
import math
import sys
import emission
from native import rows, report


def required(elapsed_ms, joint_ms, intervals, target=1.30):
    if not (0 <= joint_ms <= elapsed_ms and elapsed_ms > 0 and target > 1
            and intervals >= 0 and (intervals == 0) == (joint_ms == 0)):
        raise ValueError('invalid timing window or goal')
    saving = elapsed_ms * (1 - 1 / target)
    if joint_ms <= saving or math.isclose(joint_ms, saving, rel_tol=1e-12):
        return saving, None, None
    return saving, saving / intervals, joint_ms / (joint_ms - saving)


def budget(run=3069):
    report()
    calls = {r['case']: r for r in rows('calls') if r['run'] == run
             and r['input'] in (131072, 524288) and r['output'] == 256}
    grouped = defaultdict(list)
    for item in emission.rows():
        if item['run'] != run or item['case'] not in calls:
            continue
        emission.validate(item)
        c = calls.pop(item['case'])
        if (any(c[k] != item[k] for k in ('input', 'sessions', 'output'))
                or item['stable_ms'] > 1000 * c['elapsed_s'] or c['preemptions']):
            raise ValueError('inconsistent call and emissions')
        grouped[c['input'], 'cold' if c['reset'] else 'warm', c['sessions']].append((c, item))
    if calls or not grouped:
        raise ValueError('missing window measurements')
    yield ('run', 'input', 'cache', 'sessions', 'calls', 'mean_generate_ms', 'mean_joint_ms',
           'mean_intervals', 'saving_per_call_ms', 'saving_per_interval_ms', 'required_joint_speedup')
    for key, group in sorted(grouped.items()):
        count = len(group)
        full = sum(c['elapsed_s'] * 1000 for c, _ in group)
        joint = sum(x['stable_ms'] for _, x in group)
        intervals = sum(x['stable_intervals'] for _, x in group)
        saving, each, speed = required(full, joint, intervals)
        values = (full / count, joint / count, intervals / count, saving / count, each, speed)
        yield run, *key, count, *(None if v is None else round(v, 4) for v in values)


if __name__ == '__main__':
    csv.writer(sys.stdout, lineterminator='\n').writerows(budget())
