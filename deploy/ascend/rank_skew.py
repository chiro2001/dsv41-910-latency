"""Read existing T6/T5 rank summaries on CPU. No model, trace or host data exported."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean

import rank_trace
from report import PROFILES, TAIL_DQ, TAIL_EP
from weights import require


def breakdown(trace, world, cycles):
    """Split the local-gap spread by taking maxima before or after averaging.

    For a section of barriers j let g[t,j,r] be the local duration on rank r.
    Four nondecreasing quantities in us are
        sum_j mean_tr(g), max_r sum_j mean_t(g),
        sum_j max_r mean_t(g), sum_j mean_t max_r(g).
    Consecutive differences separate a fixed rank, different ranks by
    position and remaining variation by step. This is descriptive only.
    """
    parts = rank_trace.validate(trace, world, cycles)
    rows = trace['intervals']
    out = {}
    for label, indices in dict(all=range(88), **rank_trace.groups()).items():
        s = parts[label]
        cols = [rows[i] for i in indices]
        totals = [math.fsum(v) / 1000 for v in zip(*(c['mean_gap_us'] for c in cols))]
        bounds = (mean(totals), max(totals),
                  math.fsum(max(c['mean_gap_us']) for c in cols) / 1000,
                  math.fsum(c['max_gap_us'] for c in cols) / 1000)
        deltas = [b-a for a,b in zip(bounds, bounds[1:])]
        require(min(deltas) >= -1e-6 and
                math.isclose(sum(deltas), s['spread_ms'], abs_tol=1e-6),
                'Rank spread did not reconcile')
        out[label] = dict(gap=s['mean_gap_ms'], reduce=s['mean_reduce_ms'],
                          fixed=deltas[0], position=deltas[1], step=deltas[2],
                          fixed_rank=totals.index(max(totals)) if deltas[0] > 1e-6 else None)
    return out


def existing(root, profile, length):
    require(profile in PROFILES, 'Unknown profile')
    path = root / profile / 'operators' / str(length)
    meta = json.loads((path / 'summary.json').read_text())
    require((meta['profile'], meta['length'], meta['rank'], meta['tokens']) ==
            (profile, length, 0, 96) and meta.get('rank_trace') is True,
            'Expected a matching rank trace summary')
    trace = json.loads((path / 'ranks.json').read_text())
    parts = breakdown(trace, 8, meta['cycles'])
    collectives = {}
    for op in ('hcom_allReduce', 'hcom_allGather'):
        spans = [r for r in meta['by_name'] if r['op'] == op]
        values = (sum(r['calls_per_step'] for r in spans),
                  sum(r['mean_us_per_step'] for r in spans)/1000)
        require(all(math.isfinite(x) and x >= 0 for x in values), 'Invalid collective')
        collectives[op] = values
    return dict(cycles=trace['cycles'], sections=parts, rank0=collectives)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--profiles', nargs='+', choices=PROFILES, metavar='PROFILE', default=[TAIL_EP, TAIL_DQ])
    a = p.parse_args()
    print('ms/step   gap   reduce   fixed   position   step   fixed_rank')
    for profile in a.profiles:
        for length in (128, 2048):
            try:
                sample = existing(a.run, profile, length)
            except FileNotFoundError:
                print(profile, length, 'missing')
                continue
            print(profile, length, 'intervals', sample['cycles'])
            for op, (calls, ms) in sample['rank0'].items():
                print('rank0', op, 'calls', round(calls, 3), 'ms', round(ms, 4))
            for name, values in sample['sections'].items():
                print(name, *[f"{values[k]:.4f}" for k in ('gap','reduce','fixed','position','step')],
                      values['fixed_rank'] if values['fixed_rank'] is not None else '-')


if __name__ == '__main__':
    main()
