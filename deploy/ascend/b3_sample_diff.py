"""Pair the 06P reference with 06Q across two one-rank dummy engine launches."""
import argparse
import json
from pathlib import Path

import b3_compare as b
from weights import require

PROFILE = b.PROFILES[1]


def plans(control, trial):
    for k in ('checkpoint', 'image_id', 'base', 'devices', 'nodes', 'runtime'):
        require(control[k] == trial[k], 'Changed '+k)
    flags = control['workload']
    require(flags[:2] == ['--profile', PROFILE]
            and trial['workload'] == flags, 'Changed workload')
    left, right = control['files'], trial['files']
    require(set(left) == set(b.host.PREPARE_FILES) | set(b.EXTRA)
            and set(right) == set(left) | {b.SAMPLE_FILE}, 'Unexpected overlay set')
    for k in left:
        require(left[k] == right[k], 'Changed '+k)


def load(root):
    folder = root/'one'
    inputs = b.read(folder/'inputs.json')
    require(inputs['workload'][1]==PROFILE, 'Wrong profile')
    summary = b.shard_summary(folder, inputs, 1)
    require(b.read(folder/'summary.json') == summary, 'Incomplete summary')
    path = folder/'bench'/PROFILE/'prepare.jsonl'
    rows = [json.loads(s) for s in path.read_text().splitlines()]
    return inputs, summary, rows


def checks(summary):
    return all(summary['audit'][m][p+'greedy_match'] is True and
               summary['audit'][m][p+'checked_steps'] == [63]
               for m in ('fused', 'single') for p in ('', 'long_')) and all(
        stats[k] == [True]*4 for group in summary['lengths'].values()
        for mode,stats in group.items() if mode != 'off' for k in ('same_output','same_counters'))


def compare(ref, new):
    x, a, left = load(ref)
    y, c, right = load(new)
    plans(x,y)
    require(len(left)==len(right)==28, 'Expected four audits and 24 timing records')
    bad=[]
    for i,(s,t) in enumerate(zip(left,right)):
        require(all(s[k]==t[k] for k in ('mode','prompt','seed','tokens','temperature')), 'Unpaired request')
        require(all(isinstance(r['sha256'],str) and len(r['sha256'])==64 for r in (s,t)), 'Missing output digest')
        fields=['sha256'] if i<4 else ['sha256','counters','steps']
        def val(r,k):
            return len(r['step_ms']) if k=='steps' else r[k]
        diff=[k for k in fields if val(s,k)!=val(t,k)]
        if diff:
            bad.append(dict(length=s['prompt'],seed=s['seed'],mode=s['mode'],changed=diff))
    result=dict(observed_only=True,paired=28,changes=bad,
                gate_ok=not bad and checks(a) and checks(c), lengths={})
    for length in ('128','2048'):
        group=result['lengths'][length]={}
        for mode in b.MODES:
            r,s=(v['lengths'][length][mode] for v in (a,c))
            group[mode]=dict(reference_ms=r['mean'],candidate_ms=s['mean'],saved_ms=r['mean']-s['mean'],
                p95_ms=[r['p95'],s['p95']],norm4661=s['norm4661'],accept=[r['accept'],s['accept']],
                seed_deltas_ms=[u-v for u,v in zip(r['seed_means'],s['seed_means'])])
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('reference',type=Path,help='06P root containing one/')
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--plan',type=Path,help='06Q b3_compare plan JSON, before launching')
    g.add_argument('--trial',type=Path,help='06Q root containing one/')
    args=p.parse_args()
    if args.plan:
        old, stats, _=load(args.reference)
        require(checks(stats), 'Reference did not pass output and coverage checks')
        plans(old,b.read(args.plan))
        print('06Q reference and plan match')
    else:
        report=compare(args.reference,args.trial)
        print(json.dumps(report,allow_nan=False,indent=2))
        if not report['gate_ok']:
            raise SystemExit('Sampler audit or pairing failed. Keep the reference.')
