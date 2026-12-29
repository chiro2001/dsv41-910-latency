"""Recompute A3 single-DIE decode statistics from anonymous timed requests."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from statistics import mean, median


DEFAULT = Path(__file__).resolve().parents[1] / 'results' / 'a3_single_die.jsonl'
FIELDS = {'series', 'device', 'run', 'length', 'seed', 'drafts', 'accepted', 'step_ns'}
# Each run is a separate process. A/B are separate 910C samples. Keep session C in its own comparison.
RUNS = {
    'previous': {'A': 1},
    's5': {'A': 2, 'B': 1},
    'guard': {'A': 2, 'B': 2},
    'w1_control': {'A': 2, 'B': 2},
    'w1_stagger': {'A': 2, 'B': 2},
    'paired_attention': {'A': 1},
    'attention_control': {'A': 2, 'B': 2},
    'attention_6v': {'A': 2, 'B': 2},
    'down_control': {'A': 2, 'B': 2},
    'down_resident': {'A': 2, 'B': 2},
    'w2_control': {'A': 2, 'B': 2},
    'w2_packed': {'A': 2, 'B': 2},
    'qa_control': {'A': 2, 'B': 2},
    'qa_joined': {'A': 2, 'B': 2},
    'qa_packed_control': {'A': 2, 'B': 2},
    'qa_packed_joined': {'A': 2, 'B': 2},
    'prefetch_control': {'A': 2, 'B': 2},
    'prefetch_next': {'A': 2, 'B': 2},
    'wo_gate_control': {'A': 2, 'B': 2},
    'wo_gate_next': {'A': 2, 'B': 2},
    'target_layout_control': {'A': 1, 'B': 2},
    'target_layout_next': {'A': 1, 'B': 2},
    'draft_layout_control': {'A': 1, 'B': 2},
    'draft_layout_next': {'A': 1, 'B': 2},
    'up_control': {'A': 2, 'B': 2},
    'up_grouped': {'A': 2, 'B': 2},
    'split_control': {'A': 2, 'B': 2},
    'split_21_3': {'A': 2, 'B': 2},
    'wkv3': {'A': 1},
    'wkv4': {'A': 1, 'B': 1},
    'wkv5': {'A': 1},
    'index_control': {'C': 2},
    'index_packed': {'C': 2},
    'index_rank': {'C': 2},
    'window_history': {'C': 2},
    'window_retire': {'C': 2},
    'window_recheck': {'C': 1},
    'retire_mhc_bypass': {'C': 1},
    'retire_repeat': {'C': 2},
    'wo_a_l0': {'C': 1},
    'wo_gate_l0': {'C': 2},
    'draft_pair_control': {'C': 1},
    'draft_pair': {'C': 2},
    'token_control': {'C': 2},
    'token_query': {'C': 2},
    'query_prefetch_control': {'C': 1},
    'query_prefetch': {'C': 2},
    'draft_prepare_control': {'C': 1},
    'draft_prepare': {'C': 2},
}


def validate(rows):
    remaining = {(s, d, r, n, seed) for s, devices in RUNS.items() for d, count in devices.items()
                 for r in range(1, count + 1) for n in (128, 2048) for seed in range(77, 80)}
    counter = {}
    for row in rows:
        if not isinstance(row, dict) or set(row) != FIELDS:
            raise ValueError('Unexpected fields in timed request')
        key = tuple(row[k] for k in ('series', 'device', 'run', 'length', 'seed'))
        if any(type(row[k]) is not int for k in ('run', 'length', 'seed', 'drafts', 'accepted')):
            raise ValueError('Expected integer indices and counters')
        if any(type(v) is not str for v in key[:2]) or key not in remaining:
            raise ValueError(f'Duplicate or unrecognized request {key}')
        remaining.remove(key)
        ns = row['step_ns']
        if not isinstance(ns, list) or not ns or any(type(v) is not int or v <= 0 for v in ns):
            raise ValueError(f'Invalid step intervals in {key}')
        counts = row['drafts'], row['accepted']
        if len(ns) + 6 != counts[0] or not 0 <= counts[1] <= 5 * counts[0]:
            raise ValueError(f'Unexpected trim or acceptance count in {key}')
        if counter.setdefault(key[-2:], counts) != counts:
            raise ValueError(f'Counts do not match corresponding prompt and seed in {key}')
    if remaining:
        raise ValueError(f'Missing {len(remaining)} timed requests')


def summarize(rows):
    validate(rows)
    by_group = defaultdict(list)
    for r in rows:
        labels = [r['device']]
        if len(RUNS[r['series']]) > 1:
            labels.append('pool')
        for label in labels:
            by_group[r['series'], label, r['length']].append(r)
        # The second history run was the first control of the next experiment.
        # Include it once with the reverse-order recheck in this derived group.
        if (r['series'], r['run']) in (('window_history', 2), ('window_recheck', 1)):
            by_group['retire_control', r['device'], r['length']].append(r)
        # The first T5 control is already in the archive from the prior comparison.
        if (r['series'], r['device'], r['run']) in (('retire_repeat', 'C', 2),
                                                   ('draft_pair_control', 'C', 1)):
            by_group['draft_pair_baseline', r['device'], r['length']].append(r)
        # Reuse the last row-handoff launch for the first early-KV comparison.
        if (r['series'], r['device'], r['run']) in (('token_query', 'C', 2),
                                                   ('query_prefetch_control', 'C', 1)):
            by_group['query_prefetch_baseline', r['device'], r['length']].append(r)
        # Reuse the last early-KV launch for the first draft-preparation comparison.
        if (r['series'], r['device'], r['run']) in (('query_prefetch', 'C', 2),
                                                   ('draft_prepare_control', 'C', 1)):
            by_group['draft_prepare_baseline', r['device'], r['length']].append(r)
    for key, group in by_group.items():
        times = sorted(v for r in group for v in r['step_ns'])
        avg = mean(times) / 1e6
        accept = 1 + sum(r['accepted'] for r in group) / sum(r['drafts'] for r in group)
        yield (*key, len(times), avg, median(times) / 1e6, times[math.ceil(.95*len(times))-1] / 1e6,
               4661 / avg, accept)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('path', nargs='?', type=Path, default=DEFAULT)
    with p.parse_args().path.open() as fh:
        stats = list(summarize([json.loads(line) for line in fh]))
    print('series device input steps mean_ms median_ms p95_ms normalized_tps accepted_length')
    for series, device, n, count, avg, med, p95, norm, accept in stats:
        print(series, device, n, count, f'{avg:.4f} {med:.4f} {p95:.4f} {norm:.1f} {accept:.5f}')


if __name__ == '__main__':
    main()
