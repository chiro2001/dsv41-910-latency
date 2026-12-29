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


def _boundaries(item, draft):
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
    for pos, (i, name, ms) in enumerate(item['events']):
        if name not in wanted:
            continue
        if i not in starts and not (name == 'execute' and i in stops):
            continue
        require(0 <= i < len(rows) and name not in events[i] and math.isfinite(ms),
                f'Invalid or repeated {name} event on rank {item["rank"]}')
        events[i][name] = pos

    windows = []
    for i in idx:
        require(all(key in events[i] for key in wanted) and 'execute' in events[i+1],
                f'Incomplete diagnostic events on rank {item["rank"]} step {i}')
        windows.append([events[i][key] for key in wanted] + [events[i+1]['execute']])
    return windows


def _spans(item, draft):
    intervals = []
    for window in _boundaries(item, draft):
        i = item['events'][window[0]][0]
        boundaries = [item['events'][pos][2] for pos in window]
        parts = [b-a for a,b in zip(boundaries, boundaries[1:])]
        require(min(parts) >= 0 and parts[1] > 0 and parts[3] > 0,
                f'Unordered diagnostic events on rank {item["rank"]} step {i}')
        intervals.append(parts)
    return intervals


def worker_clocks(details, draft):
    """Submission and calling-thread clocks on one host, separate from NPU time."""
    if not any('event_wall_ns' in item for item in details):
        return {}  # Older captures kept only device timestamps.
    phases = ('before', 'target_call', 'between', 'draft_call', 'after')
    rows, wall, cpu = [], [], []
    for item in sorted(details, key=lambda d:d['rank']):
        windows = _boundaries(item, draft)
        rows.extend(item['rows'][item['events'][w[0]][0]] for w in windows)
        for key, samples in (('event_wall_ns',wall), ('event_cpu_ns',cpu)):
            if key == 'event_cpu_ns' and key not in item:
                continue  # No comparable thread clock across a thread switch.
            ticks = item.get(key, [])
            require(len(ticks) == len(item['events']) and
                    all(type(t) is int and t >= 0 for t in ticks) and
                    all(a <= b for a,b in zip(ticks,ticks[1:])),
                    f'Invalid {key} on rank {item["rank"]}')
            samples.append([[ticks[p] for p in w] for w in windows])
    require(len({len(w) for w in wall}) == 1, 'Unaligned worker intervals')

    def profile(samples):
        spans = [[b-a for a,b in zip(w,w[1:])] for rank in samples for w in rank]
        values = dict(zip(phases, (round(mean(v)/1e6,5) for v in zip(*spans))))
        values['cycle'] = round(mean(map(sum,spans))/1e6,5)
        values['max_rank_cycle'] = round(max(mean(w[-1]-w[0] for w in rank)
                                               for rank in samples)/1e6,5)
        return values

    result = dict(wall_ms=profile(wall), thread_ranks=len(cpu))
    if len(cpu) == len(wall):
        result['thread_ms'] = profile(cpu)
    if len(wall) > 1:
        # Compare the same host marker on the same step, never NPU clock origins.
        for j,name in ((0,'execute'), (1,'target'), (3,'draft')):
            skew = []
            for step in zip(*wall):
                arrivals = [rank[j] for rank in step]
                skew.append(max(arrivals)-min(arrivals))
            result[name+'_skew_ms'] = dict(mean=round(mean(skew)/1e6,5),
                p95=round(sorted(skew)[math.ceil(.95*len(skew))-1]/1e6,5))
    for key in ('engram_pending','engram_graph_inputs'):
        if all(type(r.get(key)) is bool for r in rows):
            result[key+'_fraction'] = round(mean(int(r[key]) for r in rows),5)
    return result


def stages(details, draft, *, physical=8):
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
    require(physical in (1,2,4,8) and [m['rank'] for m in means] == list(range(physical)),
            'Missing ranks in diagnostic events')
    result = dict(samples=count, ranks=means)
    clocks = worker_clocks(details, draft)
    if clocks:
        result['worker'] = clocks
    return result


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
