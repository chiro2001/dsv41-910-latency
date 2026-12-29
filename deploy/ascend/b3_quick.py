"""Read back A2 quick checks, optionally paired with an older CPU diagnostic."""
import argparse
import json
import re
from pathlib import Path
from statistics import median

from b3_host import EVENTS, _steps, host_budget
from feedback import quick
from weights import require

VM = re.compile(r'allocstall(?:_[a-z0-9_]+)?|compact_(?:stall|success|fail)|pgmajfault')


def counters(path):
    if not path.is_file():
        return {}
    result = {}
    for line in path.read_text().splitlines():
        words = line.split()
        if not words or not VM.fullmatch(words[0]):
            continue
        require(len(words) == 2 and words[1].isdigit() and words[0] not in result, 'Bad vmstat sample')
        result[words[0]] = int(words[1])
    return result


def delta(root, phase):
    a, b = [counters(root / (phase + '.' + suffix)) for suffix in ('before', 'after')]
    return {k: b[k] - a[k] if k in a and k in b and b[k] >= a[k] else None
            for k in sorted(a.keys() | b.keys())} or None


def compare_rank(values, focus):
    require(len(values) == 8 and 0 <= focus < len(values), 'Expected eight ranks')
    others = median([v for i, v in enumerate(values) if i != focus])
    return dict(focus_us=round(values[focus], 3), others_us=round(others, 3),
                ratio=round(values[focus]/others, 3) if others > 0 else None,
                slowest=[i for i, v in enumerate(values) if v == max(values)])


def probe(root, phase, focus):
    # Recompute from 8 x 32 samples, never trust a partial or edited summary.
    row = quick([root/phase])
    require(row['world'] == 8 and row['soc'] == 'a2' and row['unit'] == 'us'
            and row.get('host_path', False) == (phase == 'host') and 'ep_chain' not in row,
            'Unexpected quick run')
    if phase == 'host':
        require(row.get('stage_version') == 2 and row.get('cpu_bound') is False
                and not row.get('host_register'), 'Expected the unbound standard host probe')
    cases = {k: {pct: compare_rank(v[pct+'_us'], focus) for pct in ('p50', 'p95')}
             for k, v in row['passes'][0].items()}
    return dict(cases=cases, vmstat_window_delta=delta(root, phase))


def cpu(folder, focus):
    """Keep phases and repeats separate. Compare the same step across ranks."""
    host_budget(folder, 8)
    result = []
    for line in (folder/'prepare-cpu.jsonl').read_text().splitlines():
        r = json.loads(line)
        steps = _steps(r, 8)
        phases = {}
        for key in steps[0][0]:
            samples = [[s[key] for s in step] for step in steps]
            out = {}
            for metric, f in [('wall', lambda v: v[0]), ('thread', lambda v: v[1]),
                              ('wall_minus_thread', lambda v: v[0]-v[1])]:
                series = [[f(v)/1000 for v in rank] for rank in zip(*samples)]
                vals = [median(rank) for rank in series]
                # Wall minus thread CPU is signed. Ratios are not meaningful here.
                if metric == 'wall_minus_thread':
                    out[metric] = dict(focus_us=round(vals[focus], 3),
                                       others_us=round(median(vals[:focus]+vals[focus+1:]), 3))
                else:
                    out[metric] = compare_rank(vals, focus)
            excess = [step[focus][0]-median(v[0] for i, v in enumerate(step) if i != focus)
                      for step in samples]
            out['paired_wall_excess_p50_us'] = round(median(excess)/1000, 3)
            out['focus_events'] = (dict(zip(EVENTS, map(sum, zip(*(s[focus][2:] for s in samples)))))
                                   if len(samples[0][focus]) == 6 else None)
            phases[key] = out
        result.append(dict(mode=r['mode'], repeat=r['repeat'], steps=len(steps),
                           matches_canary=r.get('greedy_match'), phases=phases))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--quick-root', type=Path, help='06F root with host and/or core')
    p.add_argument('--cpu-dir', type=Path, help='previous 8-rank folder containing prepare-cpu.jsonl')
    p.add_argument('--focus', type=int, choices=range(8), default=1)
    a = p.parse_args()
    if not (a.quick_root or a.cpu_dir):
        p.error('Provide a result directory')
    result = dict(focus=a.focus, observed_only=True)
    if a.quick_root:
        runs = {k: probe(a.quick_root, k, a.focus) for k in ('host', 'core')
                if (a.quick_root/k/'quick.json').is_file()}
        require(runs, 'No completed probe')
        result['quick'] = runs
    if a.cpu_dir:
        result['previous_engine_cpu'] = cpu(a.cpu_dir, a.focus)
    print(json.dumps(result, allow_nan=False, indent=2))


if __name__ == '__main__':
    main()
