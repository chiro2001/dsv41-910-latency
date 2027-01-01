"""Report cold and cached native engine calls separately, with per-session TTFT ranges."""
import csv
from collections import defaultdict
import sys
from native import report, rows


def summary(run=3069):
    report()
    reqs = defaultdict(list)
    for x in rows('requests'):
        if x['run'] == run:
            reqs[x['case']].append(x)
    by_group = defaultdict(list)
    for c in rows('calls'):
        if c['run'] != run or c['input'] not in (131072, 524288) or c['output'] != 256:
            continue
        group = reqs[c['case']]
        hits = {x['cached'] for x in group}
        if hits == {0}:
            kind = 'cold'
        elif hits == {c['input'] - 128}:
            kind = 'warm'
        else:
            raise ValueError('partial cache use')
        if kind == 'warm' and any(x['first_offset_s'] != 0 for x in group):
            raise ValueError('warm requests did not start generation together')
        by_group[c['input'], kind, c['sessions']].append((c, group))
    yield ('run', 'input', 'cache', 'sessions', 'calls', 'ttft_min_s', 'ttft_max_s',
           'mean_generate_s', 'aggregate_output_tps', 'decode_window_tps',
           'minimum_overlap_s', 'preemptions')
    for (length, kind, n), samples in sorted(by_group.items()):
        if kind == 'warm':
            if len(samples) != 2:
                raise ValueError('unpaired warm test')
            (a, x), (b, y) = samples
            if (any(a[k] != b[k] for k in ('drafts', 'verified', 'accepted'))
                    or any((p['prompt_id'], p['answer_id']) != (q['prompt_id'], q['answer_id'])
                           for p, q in zip(x, y))):
                raise ValueError('warm repeats diverged')
        ttft = [q['ttft_ms'] / 1000 for _, batch in samples for q in batch]
        elapsed = sum(c['elapsed_s'] for c, _ in samples)
        span = sum(max(v['first_offset_s'] + v['decode_s'] for v in batch)
                   for _, batch in samples)
        joint = min(min(v['first_offset_s'] + v['decode_s'] for v in batch)
                    - max(v['first_offset_s'] for v in batch) for _, batch in samples)
        times = [min(ttft), max(ttft), elapsed / len(samples),
                 256 * len(ttft) / elapsed, 255 * len(ttft) / span, max(joint, 0.)]
        yield (run, length, kind, n, len(samples), *(f'{x:.4f}' for x in times),
               sum(c['preemptions'] for c, _ in samples))


if __name__ == '__main__':
    if len(sys.argv) > 2:
        raise SystemExit('usage: baseline.py [run]')
    run = int(sys.argv[1]) if len(sys.argv) == 2 else 3069
    csv.writer(sys.stdout, lineterminator='\n').writerows(summary(run))
