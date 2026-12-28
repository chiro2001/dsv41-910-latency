"""Read the two inter-stack windows of a saved 88-boundary run on CPU."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean, median

import operators
import rank_trace
from profile_gaps import coverage
from report import TAIL_EP, TAIL_DQ
from stages910 import reduction_spans
from weights import require


def split(rows, left, right):
    """Coverage union. Category totals can overlap and are not added."""
    buckets = {k: [] for k in ('visible', 'gather', 'aiv', 'uva', 'mm', 'sample')}
    for t, name, duration in rows:
        if t >= right:
            break
        if not duration or t + duration <= left:
            continue
        task = (t, t+duration)
        buckets['visible'].append(task)
        if name == 'hcom_allGather':
            buckets['gather'].append(task)
        if name == 'AivKernel':
            buckets['aiv'].append(task)
        if 'engram_host_uva_gather' in name.lower():
            buckets['uva'].append(task)
        if 'matmul' in name.lower():
            buckets['mm'].append(task)
        if any(s in name.lower() for s in ('resample', 'rejection', 'categorical', 'sampled')):
            buckets['sample'].append(task)
    d = {k: coverage(v, left, right)[0]/1000 for k,v in buckets.items()}
    d['window'] = (right-left)/1000
    d['uncovered'] = max(0., d['window']-d['visible'])
    return d


def inspect(rows, trace, rank):
    cycles = operators.windows(rows)
    rank_trace.intervals(cycles)
    require(len(cycles)==trace['cycles']+1, 'CSV cycle count differs from rank trace')
    marks = [t for t,k,_ in rows if k=='prepare_dflash_inputs']
    result = {}
    for j in rank_trace.groups()['other']:
        samples = []
        # Match rank_trace.intervals exactly. It cannot use the first cycle.
        for _, tasks in cycles[1:]:
            sums = reduction_spans(tasks)
            _, t, duration = sums[j-1]
            left, right = t+duration, sums[j][1]
            require(left <= right, 'Invalid inter-stack interval')
            samples.append((split(rows, left, right), left >= marks[3] and right <= marks[-4]))
        avg = mean(v['window'] for v,_ in samples)
        require(math.isclose(avg*1000, trace['intervals'][j]['mean_gap_us'][rank], abs_tol=.001),
                'CSV and rank trace disagree on a boundary')
        result[j] = samples
    return result


def grouped(group):
    require(group, 'Missing samples')
    values = [v for samples in group for v in samples]
    require(len({len(s) for s in group}) == 1, 'Unequal window counts')
    if not values:
        return None
    out = {k: mean(v[k] for v in values) for k in values[0]}
    out.update(count=len(group[0]), p50=median(v['window'] for v in values),
               peak=max(v['window'] for v in values))
    return out


def analyze(path, profile, length):
    meta = json.loads((path/'summary.json').read_text())
    require((meta['profile'], meta['length'], meta['tokens'], meta['rank'], meta.get('rank_trace'))
            == (profile, length, 96, 0, True), 'Wrong profile capture')
    trace = json.loads((path/'ranks.json').read_text())
    parts = rank_trace.validate(trace, 8, meta['cycles'])
    out = dict(cycle=parts['all']['cycle_ms'], other=parts['other']['mean_gap_ms'])
    for j in rank_trace.groups()['other']:
        out[j] = dict(saved=mean(trace['intervals'][j]['mean_gap_us'])/1000)
    paths = [list((path/'raw'/f'rank{i}').rglob('kernel_details.csv')) for i in range(8)]
    require(all(len(files)<=1 for files in paths), 'Duplicate rank CSV')
    if not all(paths):
        return out
    per_rank = [inspect(operators.read_csv(files[0])[0],trace,i) for i,files in enumerate(paths)]
    for j in rank_trace.groups()['other']:
        for trimmed, key in [(False,'full'), (True,'interior')]:
            out[j][key] = grouped([[x for x,keep in r[j] if keep or not trimmed] for r in per_rank])
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, required=True)
    a = p.parse_args()
    for profile in (TAIL_EP, TAIL_DQ):
        for length in (128, 2048):
            try:
                data = analyze(a.run/profile/'operators'/str(length), profile, length)
            except FileNotFoundError:
                print(profile, length, 'missing')
                continue
            print(profile,length,'cycle',round(data['cycle'],4),'other_gap',round(data['other'],4))
            for j in rank_trace.groups()['other']:
                item = data[j]
                print(j, 'saved_gap', round(item['saved'],4))
                for key in ('full','interior'):
                    row = item.get(key)
                    if row:
                        print(key, 'count_per_rank', row['count'], *[f'{k}={row[k]:.4f}' for k in
                              ('window','p50','peak','uncovered','gather','aiv','uva','mm','sample')])
                    else:
                        print(key,'unavailable')


if __name__=='__main__':
    main()
