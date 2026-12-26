"""Optional post-benchmark greedy replay and non-overlapping NPU event intervals."""
from collections import defaultdict
import math
from statistics import mean

from weights import require


def greedy_lengths(lengths):
    return list(dict.fromkeys([128, *lengths]))


def first_difference(left, right):
    """1-based token index when both runs recorded the same greedy probe."""
    if (left['prompt_sha256']!=right['prompt_sha256'] or left['output_sha256']==right['output_sha256']
            or any(left[k]!=right[k] for k in ('tokens','seed','temperature'))):
        return None
    a,b=[row.get('prefix_sha256',[]) for row in (left,right)]
    if not (len(a)==len(b)==left['tokens']==64 and
            a[-1]==left['output_sha256'] and b[-1]==right['output_sha256']):
        return None
    return next((i for i,(x,y) in enumerate(zip(a,b),1) if x!=y),None)


def _spans(item, draft):
    rows = item['rows']
    events = defaultdict(dict)
    tag = 'draft_graph' if draft == 'graph' else 'draft'
    wanted = ('execute', 'target_graph_in', 'target_graph_out', tag+'_in', tag+'_out')

    def steady(r):
        return (r['t'], r['k'], r['new']) == (6, 5, 0)

    idx = [i for i in range(len(rows)-1) if steady(rows[i]) and steady(rows[i+1])][3:-3]
    require(idx, 'No steady T6 diagnostic intervals')
    # A chunked prefill or the async flush can include a different set of
    # graph calls. Only the interval starts and their next execute matter.
    starts = set(idx)
    stops = {i+1 for i in idx}
    for i, name, ms in item['events']:
        if name not in wanted:
            continue
        if i not in starts and not (name == 'execute' and i in stops):
            continue
        require(0 <= i < len(rows) and name not in events[i] and math.isfinite(ms),
                f'Invalid or repeated {name} event on rank {item["rank"]}')
        events[i][name] = ms

    intervals = []
    for i in idx:
        require(all(key in events[i] for key in wanted) and 'execute' in events[i+1],
                f'Incomplete diagnostic events on rank {item["rank"]} step {i}')
        boundaries = [events[i][key] for key in wanted] + [events[i+1]['execute']]
        parts = [b-a for a,b in zip(boundaries, boundaries[1:])]
        require(min(parts) >= 0 and parts[1] > 0 and parts[3] > 0,
                f'Unordered diagnostic events on rank {item["rank"]} step {i}')
        intervals.append(parts)
    return intervals


def stages(details, draft):
    """NPU main-stream event times. Never add overlapping per-operation durations."""
    names = ('before_target_ms', 'target_graph_ms', 'between_ms',
             'draft_graph_ms' if draft == 'graph' else 'draft_propose_ms', 'after_draft_ms')
    means = []
    count = None
    for item in sorted(details, key=lambda x:x['rank']):
        spans = _spans(item, draft)
        if count is None:
            count = len(spans)
        require(len(spans) == count, 'Unaligned rank diagnostic intervals')
        values = dict(zip(names, map(mean,zip(*spans))))
        means.append(dict(rank=item['rank'], cycle_ms=sum(values.values()), **values))
    require([m['rank'] for m in means] == list(range(8)), 'Missing ranks in diagnostic events')
    return dict(samples=count, ranks=means)


def assess(data, warm, plan, prompts, check_trace):
    """Validate both uninstrumented repeats and the separately instrumented requests."""
    greedy = data['greedy']
    lengths = greedy_lengths(plan['lengths'])
    require([r['prompt'] for r in greedy] == [n for n in lengths for _ in range(2)],
            'Missing or reordered greedy rechecks')
    outputs = {}
    changed = []
    divergence = {}
    for n in lengths:
        pair = [r for r in greedy if r['prompt']==n]
        if n == 128:
            require(warm['prompt']==128, 'Unexpected warmup length')
            pair = [warm]+pair
        for r in pair:
            require(r['tokens']==64 and r['temperature']==0 and r['seed']==plan['seed'] and
                    prompts.setdefault(n,r['prompt_sha256'])==r['prompt_sha256'] and r['output_sha256'],
                    f'Wrong greedy diagnostic input at L={n}')
        if len({r['output_sha256'] for r in pair}) != 1:
            changed.append(n)
            positions=[first_difference(pair[0],x) for x in pair[1:]]
            if any(positions):
                divergence[n]=min(x for x in positions if x)
        outputs[n] = pair[0]['output_sha256']
    require([r['prompt'] for r in data['timed']] == plan['lengths'], 'Missing diagnostic timing')
    timings = {}
    for record in data['timed']:
        n = record['prompt']
        require(record['tokens']==96 and record['seed']==plan['seed'] and
                record['temperature']==plan['temperature'] and prompts[n]==record['prompt_sha256'],
                f'Unexpected timed diagnostic input at L={n}')
        check_trace(record)
        timings[n] = stages(record['details'],plan['draft'])
    return outputs, dict(unstable_lengths=changed, first_unstable_token=divergence, event_times=timings)
