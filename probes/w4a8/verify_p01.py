"""Recompute the single-DIE comparisons using only archived CPU data."""
import csv
import json
import statistics as st
import sys
from collections import Counter
from pathlib import Path

import numpy as np


def load(d, name, seed, ep=1):
    group = 'slot' if name.startswith('slots') else ('p01' if ep == 1 else 'ep')
    checks = (d / f'{group}checks.txt').read_text().splitlines()
    start = checks.index(name) + 1
    end = next((i for i in range(start, len(checks)) if ' ' not in checks[i]), len(checks))
    lines = checks[start:end]
    assert 'completed 96' in lines and any(s.startswith('banks 40 GiB ') for s in lines)
    if ep > 1:
        assert f'dispatch checks passed {ep}' in lines
    data = {}
    for line in (d / f'{name}.jsonl').read_text().splitlines():
        r = json.loads(line)
        layout, mode = r['layout'], r['mode']
        key = (layout, mode)
        assert f'checked {layout} {mode} [0, 48, 95]' in lines
        assert key not in data and r['seed'] == seed and r.get('ep', 1) == ep
        x = r['ms']
        assert len(x) == 96 and all(0 < a < 100 for a in x)
        assert st.mean(x) == r['avg'] and sorted(x)[91] == r['p95']
        data[key] = np.asarray(x)
    if ('packed', 'direct') in data:
        assert 'staged 86 weights' in lines
        assert lines.count('checked nz direct [0, 48, 95]') == 2
    assert ('nz', 'direct') in data
    return data


def compare(a, b, keys):
    print('mode  seed831  seed2479  mean  median  p95  paired_saved_ms  wins/192')
    for key in keys:
        ref = ('nz', key[1] if key[0] == 'packed' else 'direct')
        x = np.concatenate([a[key], b[key]])
        delta = np.concatenate([a[ref], b[ref]]) - x
        print('/'.join(key), *(f'{v:.5f}' for v in (a[key].mean(), b[key].mean(), x.mean(),
              st.median(x), sorted(x)[182], delta.mean())), int((delta > 0).sum()))


def timeline(path, version='wr22'):
    with path.open() as fp:
        rows = [(r['Name'], float(r['Start Time(us)'])) for r in csv.DictReader(fp)]
    if version in ('s4_12x2','s4_13x2+early'):
        flag=int(version=='s4_13x2+early')
        assert sum(f'lx_s4_gemmILj5120ELj640ELj144ELj1280ELj320ELb1ELb{flag}' in name for name,_ in rows)==40*7
        rows=[(name.replace('lx_s4_gemm','lx_stream_gemm').replace('lx_slots_gemm','lx_stream_gemm')
              .replace('lx_v576','lx_v320'),t) for name,t in rows]
    if version=='narrow192x2':
        # The 40 target and 3 draft layers have different kernel names.
        for symbol in ('lx_narrow_gemmILj5120ELj640ELj192','lx_v576','lx_slots_gemmILj320'):
            assert sum(symbol in name for name,_ in rows)==40*7
        rows = [(name.replace('lx_narrow_gemm','lx_stream_gemm')
                     .replace('lx_slots_gemm','lx_stream_gemm')
                     .replace('lx_v576','lx_v320'),t) for name,t in rows]
    stages = ('lx_roll','lxr_qkv_norm','lx_wo8c','lxr_ffn_gate','lx_split_dispatch',
              'lx_stream_gemmILj5120','lx_v320','lx_stream_gemmILj320','lx_restore')
    counts = {op:sum(op in name for name, _ in rows) for op in stages}
    assert all(n == 43*7 for n in counts.values()), counts
    print('task records per replay, total and custom', len(rows)/7, sum(counts.values())/7)
    layers = [i for i,(k,t) in enumerate(rows) if k=='lx_roll']
    assert len(layers) == 43 * 7
    anchors = [i-layers[0] for i in layers[::43]]
    cycles = []
    for h, (x,y) in enumerate(zip(anchors,anchors[1:])):
        c = Counter()
        c['prep'] = rows[layers[h*43]][1] - rows[x][1]
        for j in range(43):
            i = layers[h*43+j]
            end = layers[h*43+j+1] if j<42 else y
            times = [rows[i][1]]
            for op in ('SparseFlashMlaVllm', 'InplacePartialRotaryMul', 'lxr_ffn_gate',
                       'lx_split_dispatch', 'lx_stream_gemmILj5120', 'lx_v320',
                       'lx_stream_gemmILj320', 'lx_restore'):
                i = next(k for k in range(i+1, end) if op in rows[k][0])
                times.append(rows[i][1])
            times += [rows[i+1 if j==39 else end][1], rows[end][1]]
            for label,t,u in zip('front smla wo mhc_topk dispatch up act down restore prep'.split(),times,times[1:]):
                c[label] += u-t
        elapsed = rows[y][1]-rows[x][1]
        assert abs(sum(c.values())-elapsed)<.01
        c['total'] = elapsed
        cycles.append(c)
    print(version,'6 intervals, ms', {k:round(st.mean(c[k] for c in cycles)/1000, 4) for k in cycles[0]})


if __name__ == '__main__':
    root = Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent
    if (root / 'p0paired.jsonl').exists():
        p0, p1 = load(root,'p0paired',831), load(root,'p1blocks',2479)
        compare(p0, p1, [('packed','direct'),('packed','jpace')])
        assert len(p0)==6 and len(p1)==12 and len(load(root,'p1tail',831))==10
    a, b = load(root,'p1confirm1',831), load(root,'p1confirm2',2479)
    assert a.keys()==b.keys() and len(a)==9
    compare(a,b,a)
    timeline(root/'p1kernels.csv')
