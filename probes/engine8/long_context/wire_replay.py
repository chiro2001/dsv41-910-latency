"""用八路最慢区间复算路由派发、返回与可选投影的同帧回放。"""
from itertools import product
import csv
import sys
from split_sweep import stats, read

KEY = 'role sessions frame project variant'.split()
FIELDS = KEY + 'same_route ranks repeats errors'.split() + [f'ns_{i}' for i in range(24)]
OUT = KEY + 'base_us trial_us base_p95_us trial_p95_us paired_gain_us wins pass_both_frames'.split()


def report(records):
    expected = set(product(('main', 'draft'), (1, 2, 4, 8), (2, 3), (0, 1), ('rs', 'a2a')))
    raw = {}
    same = {}
    for r in records:
        key = tuple(r[k] for k in KEY)
        if key not in expected or key in raw:
            raise ValueError('未知或重复的同帧对照')
        if r['ranks'] != 8 or r['repeats'] != 4 or r['errors']:
            raise ValueError('缺路、次数不符或位型有误')
        match = r['same_route']
        if match not in (0, 1) or same.setdefault(key[:3], match) != match:
            raise ValueError('跨轮路由校验标记不一致')
        raw[key] = stats([r[f'ns_{j}'] for j in range(24)])
    if set(raw) != expected:
        raise ValueError('缺少同帧对照')

    def passed(x):
        a, b, p, q, gain, wins = x
        return a > b and p > q and gain > 0 and wins >= 5

    for key in sorted(raw):
        role, b, _, mlp, variant = key
        v = raw[key]
        ok = all(passed(raw[role, b, f, mlp, variant]) for f in (2, 3))
        yield [*key, *(x / 1000 for x in v[:5]), v[5], int(ok)]


if __name__ == '__main__':
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow(OUT)
    writer.writerows(report(read('wire_replay.csv', FIELDS)))
