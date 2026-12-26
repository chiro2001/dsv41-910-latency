"""Offline integrity, statistics and pairing for T6 TP8 W4A8 routing."""
import json
from pathlib import Path
import sys
import statistics as st


def check(root):
    lines = (root / 'nz8checks.txt').read_text().splitlines()
    expected = [f'nz8 checked {i} {(i+1)*226632}' for i in (0, 7, 15, 23, 31)]
    trace = ["prepared 40 {'validated': 40, 't6': 0, 'captured': 0, 'widths': [320]}",
             "native and worker eager, T5 fallback, events checked"]
    trace += [f'checked {i} {(i+1)*40*6*5120}' for i in (0, 32, 64, 95)]
    assert lines == expected + trace * 2
    def rows(name):
        return list(map(json.loads, (root / (name+'.jsonl')).read_text().splitlines()))
    def stats(v, count, avg, p95):
        assert len(v) == count and min(v) > 0
        assert st.mean(v) == avg and sorted(v)[int(.95*count)] == p95
    for part, seeds in [('up', [4282]), ('down', [7821]), ('confirm', [381, 536])]:
        data = rows('nz8screen'+part)
        assert {r['seed'] for r in data} == set(seeds)
        for seed in seeds:
            group = [r for r in data if r['seed'] == seed]
            control = [(0, [])]
            if part == 'up':
                control += [(288, [0, 2, 0])] + [(320, [0, j, 0]) for j in range(32)]
            elif part == 'down':
                control += [(k, [0, 2, j]) for k in (288, 320) for j in range(16)]
            else:
                modes = [(k, [q, 2, d]) for k, d in ((288, 9), (320, 3)) for q in (0, 1)]
                control += modes if seed == 381 else list(reversed(modes))
            assert [(r['k'], r['mode']) for r in group] == control
            for r in group:
                confirm = part == 'confirm'
                assert r['banks'] == 3 and r['layers'] == 40
                assert r['checked'] == (96 if confirm else 5)*40*6*5120
                stats(r['us'], 96 if confirm else 32, r['mean'], r['p95'])
                assert st.median(r['us']) == r['median']
            for k in (0, 288, 320):
                best = min((r for r in group if r['k'] == k), key=lambda r: r['median'])
                print(part, seed, k, best['mode'], 'median us', round(best['median'], 5))
    all_ms = {'native': [], 'nz': []}
    wins = 0
    for seed in (1784, 3657):
        group = rows('nzworker'+str(seed))
        order = ['native', 'nz', 'nz-b', 'native-b'] if seed == 1784 else ['nz', 'native', 'native-b', 'nz-b']
        assert [r['path'] for r in group] == order
        for r in group:
            assert r['layers'] == 40 and r['steps'] == 96 and r['seed'] == seed
            assert r['coverage'] == dict(validated=40, t6=40, captured=40, widths=[320])
            assert r['checked'] == 96*40*6*5120
            stats(r['ms'], 96, r['mean_ms'], r['p95_ms'])
        paired = {}
        for name in all_ms:
            a, b = [r['ms'] for r in group if r['path'].split('-')[0] == name]
            paired[name] = [(i+j)/2 for i, j in zip(a, b, strict=True)]
            all_ms[name].extend(a+b)
            print(seed, name, 'ms', round(st.mean(a+b), 6), 'max capture delta', round(abs(st.mean(a)-st.mean(b)), 6))
        wins += sum(b < a for a, b in zip(paired['native'], paired['nz'], strict=True))
    for key, vals in all_ms.items():
        print(key, 'mean/P50/P95/P99 ms', round(st.mean(vals), 6),
              *(round(sorted(vals)[int(len(vals)*q)], 6) for q in (.5, .95, .99)))
    a, b = (st.mean(all_ms[name]) for name in ('native', 'nz'))
    print('40 routed MLPs saved ms / % / speedup / wins', round(a-b, 6),
          round(100*(1-b/a), 5), round(a/b, 5), wins, 'of 192')


if __name__ == '__main__':
    check(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent)
