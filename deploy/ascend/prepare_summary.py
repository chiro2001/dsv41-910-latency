"""Summarize existing T6 crossover data. No model, profile or NPU required."""
import argparse
import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean, median

PHASES = ('inputs', 'tables', 'metadata', 'engram')


def cpu_summary(rows):
    """Compare the same rank's phases before taking the maximum across ranks."""
    rows = sorted(rows, key=lambda row: row['rank'])
    if [r['rank'] for r in rows] != list(range(8)):
        raise ValueError('Incomplete or duplicate T6 ranks')
    steps = [r['samples'] for r in rows]
    n = len(steps[0])
    if not n or any(len(s) != n for s in steps):
        raise ValueError('Unaligned T6 diagnostic requests')
    front, spread, winners = [], [], Counter()
    for step in zip(*steps):
        if any(set(s) != set(PHASES) for s in step):
            raise ValueError('Missing T6 phase')
        costs = [sum(s[p][0] for p in PHASES[:3])/1000 for s in step]
        winner = max(range(8), key=costs.__getitem__)
        winners[winner] += 1
        front.append(costs[winner])
        spread.append(costs[winner]-median(costs))
    def p95(v):
        return sorted(v)[math.ceil(.95*len(v))-1]
    return dict(steps=n, pre_engram_max_mean_us=round(mean(front),1),
                pre_engram_max_p95_us=round(p95(front),1),
                max_minus_median_p95_us=round(p95(spread),1),
                slowest_rank_counts=dict(sorted(winners.items())))


def summarize(folder):
    result = json.loads((folder/'prepare.json').read_text())
    mode = result['candidate']
    print(result['profile'], result['weights'], mode,
          'greedy', result['greedy_match'], result.get('long_greedy_match'))
    for prompt, data in result['lengths'].items():
        for m in ('off', mode):
            d = data[m]
            print(prompt, m, 'ms', round(d['mean'],3), 'P95', round(d['p95'],3),
                  'norm', round(d['norm4661'],1), 'accept', round(d['accept'],3))
        print('paired savings ms', [round(x,3) for x in data['paired_ms_saved']],
              'outputs', data['same_output'], 'counters', data['same_counters'])
    cpu = folder/'prepare-cpu.jsonl'
    if cpu.exists():
        for line in cpu.read_text().splitlines():
            d = json.loads(line)
            print(d['mode'], d['repeat'], 'greedy', d['greedy_match'], cpu_summary(d['ranks']))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder', type=Path, help='profile folder containing prepare.json')
    summarize(p.parse_args().folder)
