"""Read the pre-comparison requests and the crossover in original file order."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean

from prepare_tail import check, describe, MODES
from report import measure


def parse_requests(folder, profile):
    with (folder / 'requests.jsonl').open() as src:
        for line in src:
            r = json.loads(line)
            xs = measure(r, profile, 'graph')
            yield dict(r, mode='off', step_ms=xs[0], rank_means=[mean(v) for v in xs])


def history(ordinary, paired, threshold=25.):
    check(math.isfinite(threshold) and threshold > 0, 'bad threshold')
    result = []
    for phase, rows in [('ordinary', ordinary), ('compare', paired)]:
        for index, r in enumerate(rows, 1):
            mode = r['mode']
            audit = mode.startswith('check-')
            check(mode.removeprefix('check-') in MODES, 'unknown arm')
            item = dict(phase=phase, index=index, mode=mode, prompt=r['prompt'],
                        seed=r['seed'], tokens=r['tokens'], temperature=r['temperature'])
            if not audit:
                xs = r['step_ms']
                row = describe(xs, threshold)
                q = len(xs) // 4
                check(q and len(r['rank_means']) == 8 and math.isclose(r['rank_means'][0], row['mean']),
                      'missing rank or short capture')
                item.update(row, first_quarter=mean(xs[:q]), last_quarter=mean(xs[-q:]))
            result.append(item)
    return result


def compare(rows):
    """Keep unpaired rows visible. Only compare an unambiguous workload match."""
    buckets = {}
    for row in rows:
        if 'mean' not in row or row['mode'] != 'off':
            continue
        key = tuple(row[k] for k in ('prompt', 'seed', 'tokens', 'temperature'))
        buckets.setdefault(key, {}).setdefault(row['phase'], []).append(row['mean'])
    for key, phases in buckets.items():
        old, new = (phases.get(p, []) for p in ('ordinary', 'compare'))
        ok = len(old) == len(new) == 1
        yield dict(workload=key, ordinary_count=len(old), compare_count=len(new),
                   compare_minus_ordinary_ms=new[0] - old[0] if ok else None)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder', type=Path)
    args = p.parse_args()
    folder = args.folder
    meta = json.loads((folder / 'prepare.json').read_text())
    check(meta['candidate'] == 'compare', 'need compare mode')
    with (folder / 'prepare.jsonl').open() as source:
        paired = history([], (json.loads(line) for line in source))
    # Print comparison rows even if the earlier archive is missing or incompatible.
    for row in paired:
        print(json.dumps(row, allow_nan=False))
    before = history(parse_requests(folder, meta['profile']), [])
    for row in before:
        print(json.dumps(row, allow_nan=False))
    for row in compare(before + paired):
        print(json.dumps(row, allow_nan=False))


if __name__ == '__main__':
    main()
