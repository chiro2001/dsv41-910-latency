"""Post-run T6 host diagnostics, separate from the timed decode requests."""
import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean

MODES = ('off', 'fused', 'single')
PHASES = ('inputs', 'tables', 'metadata', 'engram')
EVENTS = ('minor_faults', 'major_faults', 'voluntary_switches', 'involuntary_switches')


def _steps(row, physical):
    ranks = row['ranks']
    if not isinstance(ranks, list) or any(type(r['rank']) is not int for r in ranks):
        raise ValueError('Invalid host rank')
    ranks = sorted(ranks, key=lambda r: r['rank'])
    if [r['rank'] for r in ranks] != list(range(physical)):
        raise ValueError('Incomplete or duplicate host ranks')
    samples = [r['samples'] for r in ranks]
    if any(not isinstance(s, list) or not s or len(s) != len(samples[0]) for s in samples):
        raise ValueError('Unaligned host steps')
    if any(not isinstance(s, dict) for rank in samples for s in rank):
        raise ValueError('Invalid host sample')
    return list(zip(*samples))


def _stats(steps):
    # Break ties by lowest rank. Pair CPU and counters with this same wall sample.
    winners = [max(range(len(step)), key=lambda r: step[r][0]) for step in steps]
    slow = [step[r] for step, r in zip(steps, winners)]
    hist = Counter(winners)
    out = dict(slowest_rank_counts={str(r): hist[r] for r in sorted(hist)})
    for name, values in [('wall', [s[0] for s in slow]),
                         ('cpu', [s[1] for s in slow]),
                         ('wall_minus_cpu', [s[0]-s[1] for s in slow])]:
        out[name+'_mean_us'] = round(mean(values)/1000, 3)
        out[name+'_p95_us'] = sorted(values)[math.ceil(.95*len(values))-1]/1000
    if len(slow[0]) == 6:
        def counts(samples):
            return dict(zip(EVENTS, map(sum, zip(*(s[2:] for s in samples)))))
        out['slowest_rank_events'] = counts(slow)
        out['all_rank_events'] = counts(s for step in steps for s in step)
    return out


def host_budget(folder, physical):
    """Pool both repeats by step. Times are microseconds, events are counts.

    Wall minus calling-thread CPU is a signed clock difference. It cannot
    establish recoverable time or a reduction in end-to-end decode latency.
    """
    if type(physical) is not int or physical not in (1, 2, 4, 8):
        raise ValueError('Expected 1, 2, 4 or 8 host ranks')
    rows = [json.loads(s) for s in (Path(folder)/'prepare-cpu.jsonl').read_text().splitlines()]
    expected = [(m, i) for m in MODES for i in range(2)]
    if (any(type(r['repeat']) is not int for r in rows)
            or [(r['mode'], r['repeat']) for r in rows] != expected):
        raise ValueError('Expected two host requests per mode in crossover order')
    if any('greedy_match' in r and type(r['greedy_match']) is not bool for r in rows):
        raise ValueError('Invalid host greedy match')
    out = {}
    for mode in MODES:
        pair = [r for r in rows if r['mode'] == mode]
        repeats = [_steps(r, physical) for r in pair]
        steps = repeats[0] + repeats[1]
        first = steps[0][0]
        phases = PHASES + ('lookup',) if 'lookup' in first else PHASES
        width = len(first['inputs']) if isinstance(first.get('inputs'), list) else 0
        for step in steps:
            for sample in step:
                if set(sample) != set(phases):
                    raise ValueError('Missing or unexpected host phase')
                for values in sample.values():
                    if (width not in (2, 6) or not isinstance(values, list) or len(values) != width
                            or any(type(v) is not int or v < 0 for v in values)):
                        raise ValueError('Invalid host clocks or resource counts')

        # Sum the four calls within each rank before choosing the slowest rank.
        # Optional lookup runs later in the forward context and stays separate.
        totals = [[tuple(map(sum, zip(*(s[p] for p in PHASES)))) for s in step] for step in steps]
        out[mode] = dict(steps=len(steps), repeat_steps=list(map(len, repeats)),
                         greedy_match=[r.get('greedy_match') for r in pair],
                         phases={p: _stats([[s[p] for s in step] for step in steps]) for p in phases},
                         total=_stats(totals))
    return out
