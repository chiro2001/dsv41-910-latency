"""Offline checks for resident A on the 576-column TP8 NZ W1 projection."""
from pathlib import Path
from statistics import mean, median
import sys

import numpy as np

from verify_s4 import read, samples


def verify(root):
    probe = read(root, 'nz_resident_screen')
    assert [r['mode'] for r in probe] == [-1, *range(17), *range(24, 41)]
    base = probe[0]['ms']
    for r in probe:
        times = r['ms']
        assert r['seed'] == 4893 and r['layers'] == r['banks'] == 40
        assert len(times) == 32 and min(times) > 0
        assert r['checked'] == len(times) * 40 * 72 * 576
        assert r['wins'] == sum(t < u for t, u in zip(times, base))
        assert r['mean'] == mean(times) and r['median'] == median(times)
    print('W1', [(r['mode'], round(r['mean'], 5), r['wins']) for r in probe
                  if r['mode'] in (-1, 12, 34, 37)])

    # Verify complete coverage for both physical orders of the 24 cube tasks.
    for order in ('token', 'lane'):
        pairs = [(i // 4, i % 4) if order == 'token' else (i % 6, i // 6)
                 for i in range(24)]
        assert sorted(pairs) == [(t, lane) for t in range(6) for lane in range(4)]
    for rotate in (False, True):
        counts = [0] * 4
        for task in range(6):
            wide = (task // 2 + 2 * (task % 2)) % 4 if rotate else task % 4
            columns = []
            for lane in range(4):
                start = lane * 128 + 64 * (lane > wide)
                width = 192 if lane == wide else 128
                counts[lane] += width // 64
                columns.extend(range(start, start + width))
            assert columns == list(range(576))
        assert sorted(counts) == [13, 13, 14, 14]

    log = (root / 'nz_resident_checks.txt').read_text().splitlines()
    suffix = '+qb9+wb5+cmp4+sa2+cp9+win2'
    stats = {}
    for seed, order in [(4918, [412, 4, 437, 434]), (6591, [434, 437, 4, 412])]:
        name = f'nz_resident_{seed}'
        assert log.count(name) == 1
        start = log.index(name) + 1
        end = log.index('nz_resident_6591') if seed == 4918 else len(log)
        part = log[start:end]
        keys = ['nz' + str(i) + suffix for i in order]
        modes = keys + [k + '+b' for k in reversed(keys)]
        rows = samples(root, name, 96, seed)
        assert list(rows) == ['direct', *modes]
        assert all(r['layout'] == 'nz' for r in read(root, name))
        assert any(line.startswith('banks 40 GiB ') for line in part)
        assert 'completed 96' in part
        for k in rows:
            assert 'checked nz ' + k + ' [0, 48, 95]' in part
        full = keys if seed == 4918 else modes
        assert 'all outputs 96 43 125337600 ' + ' '.join(full) in part
        for i, key in zip(order, keys):
            paired = (rows[key] + rows[key + '+b']) * .5
            stats.setdefault(i, []).append(paired)
    ref = np.concatenate(stats[4])
    for i in (4, 412, 434, 437):
        elapsed = np.concatenate(stats[i])
        print('TP8 43 layers', i, 'means', [round(float(v.mean()), 5) for v in stats[i]],
              'saved us', round(float((ref - elapsed).mean() * 1000), 2),
              'wins', int((elapsed < ref).sum()), '/', len(ref))


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions for offline checks')
    verify(Path(sys.argv[1]) if len(sys.argv) == 2 else Path(__file__).resolve().parent)
