"""Summarize existing T6 crossover data. No model, profile or NPU required."""
import argparse
import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean, median

PHASES = ('inputs', 'tables', 'metadata', 'engram')


def cpu_summary(rows, *, physical=8):
    """Compare the same rank's phases before taking the maximum across ranks."""
    rows = sorted(rows, key=lambda row: row['rank'])
    if physical not in (1, 2, 4, 8) or [r['rank'] for r in rows] != list(range(physical)):
        raise ValueError('Incomplete or duplicate T6 ranks')
    steps = [r['samples'] for r in rows]
    n = len(steps[0])
    if not n or any(len(s) != n for s in steps):
        raise ValueError('Unaligned T6 diagnostic requests')
    phases = PHASES+('lookup',) if 'lookup' in steps[0][0] else PHASES
    front, spread, lookup, winners = [], [], [], Counter()
    for step in zip(*steps):
        if any(set(s) != set(phases) for s in step):
            raise ValueError('Missing T6 phase')
        if 'lookup' in phases:
            lookup.append(max(s['lookup'][0]/1000 for s in step))
        costs = [sum(s[p][0] for p in PHASES[:3])/1000 for s in step]
        winner = max(range(physical), key=costs.__getitem__)
        winners[winner] += 1
        front.append(costs[winner])
        spread.append(costs[winner]-median(costs))
    def p95(v):
        return sorted(v)[math.ceil(.95*len(v))-1]
    out = dict(steps=n, pre_engram_max_mean_us=round(mean(front),1),
                pre_engram_max_p95_us=round(p95(front),1),
                max_minus_median_p95_us=round(p95(spread),1),
                slowest_rank_counts=dict(sorted(winners.items())))
    if lookup:
        out.update(lookup_max_mean_us=round(mean(lookup),1), lookup_max_p95_us=round(p95(lookup),1))
    return out


def trace_details(folder, prompt, mode):
    path = folder/'operators'/str(prompt)
    data = json.loads((path/'summary.json').read_text())
    if data['prepare_mode'] != mode or str(data['length']) != str(prompt):
        raise ValueError('T6 trace mode or length does not match the crossover')
    tasks = ('slot_pair', 'plan_lookup', 'gather_block_tables', 'compute_slot_mappings',
             'input6', 'prepare_slots', 'metadata', 'one', 'look', 'publish_pair', 'hcom_allGather')
    ops = {x['op']: x for x in data['by_name'] if x['op'] in tasks}
    out = dict(mode=mode, profiled_cycles=data['cycles'],
               rank0_records_per_cycle=data['records_per_cycle'],
               rank0_calls={k: round(x['calls_per_step'],2) for k,x in ops.items()},
               rank0_us_per_cycle={k: round(x['mean_us_per_step'],2) for k,x in ops.items()})
    if data.get('rank_trace'):
        ranks = json.loads((path/'ranks.json').read_text())
        if ranks['world'] != 8 or ranks['cycles'] != data['cycles']-1:
            raise ValueError('Unaligned T6 rank profile')
        out['boundaries'] = {}
        for idx in (80,87):
            row = ranks['intervals'][idx]
            if (row['index'] != idx or len(row['mean_gap_us']) != 8
                    or len(row['mean_reduce_us']) != 8):
                raise ValueError('Incomplete T6 rank intervals')
            out['boundaries'][idx] = dict(
                mean_of_max_gap_us=round(row['max_gap_us'],1),
                mean_gap_by_rank_us=[round(t,1) for t in row['mean_gap_us']],
                mean_reduce_by_rank_us=[round(t,1) for t in row['mean_reduce_us']])
    return out


def summarize(folder):
    result = json.loads((folder/'prepare.json').read_text())
    physical = result.get('physical', 8)
    if physical < 8:
        print(physical, 'physical workers, logical TP8 dummy shards')
    mode = result['candidate']
    print(result['profile'], result['weights'], mode,
          'greedy', result['greedy_match'], result.get('long_greedy_match'))
    print('checked', result.get('checked_steps'), result.get('long_checked_steps'))
    modes = {'lookup': ('off', 'single', 'lookup'),
             'compare': ('off', 'fused', 'single')}.get(mode, ('off', mode))
    if mode == 'compare':
        print('single vs off above, fused vs off audit', result['fused_audit'])
    for prompt, data in result['lengths'].items():
        for m in modes:
            d = data[m]
            print(prompt, m, 'ms', round(d['mean'],3), 'P95', round(d['p95'],3),
                  'norm', round(d['norm4661'],1), 'accept', round(d['accept'],3))
        print('paired savings ms', [round(x,3) for x in data['paired_ms_saved']],
              'outputs', data['same_output'], 'counters', data['same_counters'])
        if mode=='lookup':
            pair = data['vs_single']
            print('lookup vs single ms', [round(x,3) for x in pair['paired_ms_saved']],
                  'outputs', pair['same_output'], 'counters', pair['same_counters'])
        if mode == 'compare':
            for key, label in [('vs_fused','single vs fused'),('fused_vs_off','fused vs off')]:
                pair = data[key]
                print(label, 'ms saved', [round(x,3) for x in pair['paired_ms_saved']],
                      'outputs', pair['same_output'], 'counters', pair['same_counters'])
        if (folder/'prepare-trace').is_dir():
            dest = folder/'prepare-trace'
            arms = [(dest/m, m) for m in modes[1:]] if mode == 'compare' else [(dest,mode)]
            for root, m in [(folder,'off'), *arms]:
                if (root/'operators'/prompt/'summary.json').is_file():
                    print('profile',prompt,trace_details(root,prompt,m))
                else:
                    print('profile incomplete',prompt,m)
    cpu = folder/'prepare-cpu.jsonl'
    if cpu.exists():
        for line in cpu.read_text().splitlines():
            d = json.loads(line)
            print(d['mode'], d['repeat'], 'greedy', d['greedy_match'], cpu_summary(d['ranks'], physical=physical))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder', type=Path, help='profile folder containing prepare.json')
    summarize(p.parse_args().folder)
