"""Offline task 06 review. Keep coverage, output agreement and device windows separate."""
import argparse
import json
from pathlib import Path
import re

from b3_compare import MODES, PROFILE, STAGES, compare, read
from weights import require

PHASES = ('before_target_ms', 'target_graph_ms', 'between_ms', 'draft_graph_ms', 'after_draft_ms')


def signature(value):
    require(isinstance(value, str) and re.fullmatch('[0-9a-f]{64}', value), 'Invalid output digest')
    return value


def review_stage(path, stage, previous):
    folder = path/'bench'/PROFILE
    warm = read(folder/'canary.json')
    require((warm['prompt'], warm['tokens'], warm['temperature'], warm['seed']) == (128, 64, 0, 77),
            'Unexpected greedy reference')
    baseline = signature(warm['output_sha256'])
    rows = [json.loads(line) for line in (folder/'prepare.jsonl').read_text().splitlines()]
    for row in rows:
        signature(row['sha256'])
    repeats = {m: stage['cpu'][m]['greedy_match'] for m in MODES}
    require(all(len(xs)==2 and all(type(v) is bool for v in xs) for xs in repeats.values()),
            'Missing L128 CPU greedy repeats')
    flags = []
    if not all(repeats['off']):
        flags.append('off_differs_from_canary_in_cpu_probe')
    for m in MODES[1:]:
        if not all(repeats[m]):
            flags.append(m+'_differs_from_canary_in_cpu_probe')
    report = {}
    for n, prefix in [('128',''), ('2048','long_')]:
        # b3_compare already checked the exact run order and coverage counts.
        checks = {r['mode'][6:]: r['sha256'] for r in rows[:4] if str(r['prompt'])==n}
        ok = {m: stage['audit'][m][prefix+'greedy_match'] for m in MODES[1:]}
        require(all(type(v) is bool for v in ok.values()), 'Invalid greedy match flag')
        if n=='128':
            require(all((checks[m]==baseline)==ok[m] for m in ok), 'Inconsistent L128 canary')
        # L2048's off reference digest was not saved in task 06.
        equal = checks['fused']==checks['single']
        require((not equal or len(set(ok.values()))==1) and (equal or not all(ok.values())),
                'Contradictory greedy comparisons')
        for m in ok:
            if not ok[m]:
                flags.append(n+'_'+m+'_greedy_mismatch')
        modes = {}
        for m in MODES:
            stats = stage['lengths'][n][m]
            diag = stage['events'][m][n]
            r0 = diag['ranks'][0]
            result = dict(mean_ms=stats['mean'], p95_ms=stats['p95'], norm4661=stats['norm4661'],
                          accept=stats['accept'], seed_means=stats['seed_means'],
                          device_rank0_ms={k:r0[k] for k in ('cycle_ms', *PHASES)},
                          worker_skew_ms={k:v for k,v in diag.get('worker',{}).items()
                                          if k in ('execute_skew_ms','target_skew_ms','draft_skew_ms')})
            if previous:
                base = previous['events'][m][n]['ranks'][0]
                result['delta_mean_ms'] = stats['mean']-previous['lengths'][n][m]['mean']
                result['delta_device_rank0_ms'] = {k:r0[k]-base[k] for k in ('cycle_ms', *PHASES)}
            if m!='off':
                result.update(checked_steps=stage['audit'][m][prefix+'checked_steps'],
                              greedy_matches_off=ok[m], same_output=stats['same_output'],
                              same_counters=stats['same_counters'])
            modes[m] = result
        report[n] = dict(greedy_candidates_equal=equal, modes=modes)
    return dict(observed_only=True, flags=flags, cpu_l128_matches_canary=repeats, lengths=report)


def review(root, through):
    keys = list(STAGES)
    limit = keys.index(through)+1
    before = keys[limit] if limit<len(keys) else None
    stages = compare(root, before=before)['stages']
    require(list(stages)==keys[:limit], 'Incomplete stage sequence')
    result = {}
    prev = None
    for name, data in stages.items():
        result[name] = review_stage(root/name, data, prev)
        prev = data
    return result


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output', type=Path)
    p.add_argument('--through', choices=STAGES, required=True)
    args = p.parse_args()
    print(json.dumps(review(args.output, args.through), indent=2, allow_nan=False))
