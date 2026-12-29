"""Offline task 06 review. Keep coverage, output agreement and device windows separate."""
import argparse
import json
from pathlib import Path
import re

from b3_compare import MODES, PROFILE, STAGES, compare, eight_bench_summary, read
from diagnostics import assess
from report import measure, validate_options
from weights import require

PHASES = ('before_target_ms', 'target_graph_ms', 'between_ms', 'draft_graph_ms', 'after_draft_ms')


def signature(value):
    require(isinstance(value, str) and re.fullmatch('[0-9a-f]{64}', value), 'Invalid output digest')
    return value


def review_stage(folder, stage, previous):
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


def replay_verdict(bench, plan, diagnostics):
    """A failed greedy replay is saved before report() raises. Never infer host status."""
    path = bench/'summary.json'
    if not path.exists():
        return 'inner_summary_missing'
    result = read(path)
    require(result['soc']==plan['soc'] and result['image_id']==plan['image_id']
            and result['weights']==plan['weights'] and list(result['profiles'])==[PROFILE]
            and list(result['diagnostics'])==[PROFILE], 'Unrelated inner benchmark summary')
    saved = result['diagnostics'][PROFILE]
    for key in ('unstable_lengths','first_unstable_token'):
        # A JSON round trip turns the integer prompt keys into strings.
        require(saved[key]==json.loads(json.dumps(diagnostics[key])),
                'Raw replay disagrees with inner benchmark summary: '+key)
    unstable = bool(diagnostics['unstable_lengths'])
    # Task 06D runs one dummy profile, hence no cross-profile comparisons.
    require(result['failed_comparisons']==([PROFILE+'_unstable'] if unstable else []),
            'Unexpected or inconsistent inner benchmark failures')
    return 'off_greedy_replay_rejected' if unstable else 'no_replay_rejection'


def inspect_eight(bench, inputs, four):
    """Read finished crossover files even if the host stopped before writing its outer summary."""
    plan = read(bench/'plan.json')
    expected = dict(soc='a2', weights='dummy', lengths=[128,2048], tokens=256, repeat=4,
                    seed=77, temperature=1, memory=.9, context=8192, draft='graph', diagnose=True,
                    hccl_mode='inherit', sum_method='native', prepare_cpu=True, prepare_events=True,
                    prepare_t6='compare', triton_cache=True, operators=False)
    for k, v in expected.items():
        require(plan.get(k)==v, 'Unexpected eight-rank plan field: '+k)
    require(plan['revision']==inputs['revision'], 'Different host revision')
    folder = bench/PROFILE
    check, done = read(bench/'check'/'done.json'), read(folder/'done.json')
    require(check['hccl']=='passed' and len(check['chips'])==8 and done['profile']==PROFILE
            and done['soc']==check['soc']=='a2' and done['versions']==check['versions']
            and done['checkpoint']==check['checkpoint']==plan['checkpoint']
            and done['sum_method']=='native' and done['hccl_mode']=='inherit'
            and done['diagnose'] is True, 'Incomplete or mismatched device record')
    validate_options(done['options'], PROFILE, plan)
    data = eight_bench_summary(bench, inputs)
    _, diagnostics = assess(read(folder/'diagnostics.json'), read(folder/'canary.json'),
                            plan, {}, lambda r: measure(r, PROFILE, plan['draft']))
    result = review_stage(folder, data, four)
    result.update(source='raw_eight_diagnostics_only', host_exit_verified=False,
                  inner_replay_verdict=replay_verdict(bench, plan, diagnostics),
                  unstable_lengths=diagnostics['unstable_lengths'],
                  first_unstable_token=diagnostics['first_unstable_token'])
    if result['unstable_lengths']:
        result['flags'].append('unstable_off_greedy_replay')
    return result


def review(root, through, inspect=()):
    require(not inspect or through=='four', 'Use --through four to inspect separate eight-rank files')
    keys = list(STAGES)
    limit = keys.index(through)+1
    before = keys[limit] if limit<len(keys) else None
    stages = compare(root, before=before)['stages']
    require(list(stages)==keys[:limit], 'Incomplete stage sequence')
    result = {}
    prev = None
    for name, data in stages.items():
        result[name] = review_stage(root/name/'bench'/PROFILE, data, prev)
        prev = data
    if inspect:
        plans = read(root/'one'/'inputs.json')
        seen = set()
        for num, bench in enumerate(inspect, 1):
            require(bench.resolve() not in seen, 'Repeated directory')
            seen.add(bench.resolve())
            result['inspect_eight_'+str(num)] = inspect_eight(bench, plans, prev)
    return result


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output', type=Path)
    p.add_argument('--through', choices=STAGES, required=True)
    p.add_argument('--inspect-eight', type=Path, action='append', default=[], metavar='BENCH',
                   help='Inspect a completed eight-rank bench directory separately, without a success claim')
    args = p.parse_args()
    print(json.dumps(review(args.output, args.through, args.inspect_eight), indent=2, allow_nan=False))
