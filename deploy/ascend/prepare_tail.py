"""Offline 04U/V crossover drift checks using only the existing rank-0 intervals."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean, median

MODES = ('off', 'fused', 'single')


def check(ok, why):
    if not ok:
        raise ValueError(why)


def describe(xs, threshold):
    check(xs and all(math.isfinite(x) and x > 0 for x in xs), 'invalid step timing')
    run = longest = 0
    for x in xs:
        run = run + 1 if x > threshold else 0
        longest = max(longest, run)
    return dict(n=len(xs), mean=mean(xs), p50=median(xs),
                p95=sorted(xs)[math.ceil(.95 * len(xs)) - 1], peak=max(xs),
                slow=sum(x > threshold for x in xs), longest=longest,
                excess_ms=mean(max(0., x - threshold) for x in xs))


def analyze(meta, records, threshold=25.):
    check(math.isfinite(threshold) and threshold > 0, 'invalid threshold')
    check(meta['candidate'] == 'compare', 'expected compare mode')
    rows = [r for r in records if not r['mode'].startswith('check-')]
    expected = [(n, seed, m) for n in (128, 2048) for seed in range(77, 81)
                for m in (MODES if seed % 2 else MODES[::-1])]
    check([(r['prompt'], r['seed'], r['mode']) for r in rows] == expected,
          'need complete 04U/V order, lengths and seeds')
    out = dict(weights=meta['weights'], threshold_ms=threshold, chronological=[], lengths={})
    expected_tokens = {'real': 512, 'dummy': 256}[meta['weights']]
    out['tokens'] = expected_tokens
    for i, row in enumerate(rows):
        n, seed, mode = expected[i]
        check(row['tokens'] == expected_tokens and row['temperature'] == 1, 'wrong workload')
        xs = row['step_ms']
        stats = describe(xs, threshold)
        rank = row['rank_means']
        check(len(rank) == 8 and all(math.isfinite(x) and x > 0 for x in rank)
              and math.isclose(rank[0], stats['mean']), 'wrong rank means')
        check(len(xs) >= 4, 'short capture')
        q = len(xs) // 4
        out['chronological'].append(dict(order=i + 1, prompt=n, seed=seed, mode=mode,
                                         first_quarter=mean(xs[:q]), last_quarter=mean(xs[-q:]),
                                         rank_mean_range=max(rank) - min(rank), **stats))
    for n in (128, 2048):
        summary = meta['lengths'][str(n)]
        result = out['lengths'][str(n)] = {}
        for mode in MODES:
            group = [r for r in rows if r['prompt'] == n and r['mode'] == mode]
            pooled = describe([x for r in group for x in r['step_ms']], threshold)
            # Consecutive slow intervals cannot span two separate requests.
            pooled['longest'] = max(describe(r['step_ms'], threshold)['longest'] for r in group)
            recorded = summary[mode]
            check(all(math.isclose(recorded[k], pooled[k]) for k in ('n','mean','p50','p95')),
                  'summary and request log disagree')
            means = [mean(r['step_ms']) for r in group]
            result[mode] = dict(**pooled, request_means=means, accept=recorded['accept'],
                                decode_tps=recorded['decode_tps'])
        for left, right, label in [('off','single',None), ('off','fused','fused_vs_off'),
                                   ('fused','single','vs_fused')]:
            diff = [a-b for a,b in zip(result[left]['request_means'], result[right]['request_means'])]
            paired = summary[label] if label else summary
            check(len(paired['paired_ms_saved']) == 4 and all(
                math.isclose(x,y,abs_tol=1.e-9) for x,y in zip(diff,paired['paired_ms_saved'])),
                'paired savings disagree')
            result[left + '_minus_' + right] = dict(
                savings_ms=diff, forward_mean=mean(diff[::2]), reverse_mean=mean(diff[1::2]),
                same_output=paired['same_output'], same_counters=paired['same_counters'])
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--threshold', type=float, default=25.)
    args = parser.parse_args()
    meta = json.loads((args.folder / 'prepare.json').read_text())
    with (args.folder / 'prepare.jsonl').open() as f:
        print(json.dumps(analyze(meta, (json.loads(r) for r in f), args.threshold),
                         allow_nan=False, indent=2))


if __name__ == '__main__':
    main()
