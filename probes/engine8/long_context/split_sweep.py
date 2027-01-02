"""复算两个真实解码帧的本地专家分块、索引按会话分片结果。"""
from collections import defaultdict
import csv
from statistics import median
import sys

from expert_time import ORDER
from memory import ROOT

LAYERS = {'c2': (2, 8, 14), 'source': (20,), 'consumer': (24, 28, 32, 36)}
DIFF = ('sessions frame width layer ranks top length candidate candidate_length '
        'reordered_rows changed_rows padding reference_errors transport_errors passed').split()
KEY = 'role sessions frame variant'.split()
MEASURE = KEY + ['ranks', 'repeats', 'errors'] + [f'ns_{i}' for i in range(24)]
RESULT = KEY + 'base_us trial_us base_p95_us trial_p95_us paired_gain_us wins local_screen_pass'.split()


def read(name, columns):
    with (ROOT / name).open(newline='') as f:
        rows = csv.DictReader(f)
        if rows.fieldnames != columns:
            raise ValueError('字段不匹配')
        for r in rows:
            yield {k: v if k in ('role', 'variant') else int(v) for k, v in r.items()}


def allowed(diffs):
    hits = {}
    for r in diffs:
        b, f, w, layer = (r[k] for k in ('sessions', 'frame', 'width', 'layer'))
        key = b, f, w, layer
        if (key in hits or r['ranks'] != 8 or r['reference_errors'] or r['transport_errors']
                or any(v < 0 for v in r.values())):
            raise ValueError('重复或同帧参考与回传有误')
        src = ['candidate', 'candidate_length', 'reordered_rows', 'changed_rows', 'padding']
        if layer != 20 and any(r[k] for k in src):
            raise ValueError('非候选源额外返回了块表')
        active = r['candidate'] - r['padding']
        rows = r['reordered_rows'] + r['changed_rows']
        if not (0 <= rows <= min(active, 6*b) and (active == 0) == (rows == 0)):
            raise ValueError('有效位差与发生变化的行数不符')
        expected = int(not any(r[k] for k in ('top', 'length', 'candidate', 'candidate_length')))
        if r['passed'] != expected:
            raise ValueError('错误的分片判定')
        hits[key] = expected
    required = set()
    ok = set()
    for b in (2, 4, 8):
        for w in (1, 2, 4):
            if w >= b:
                continue
            for role, group in LAYERS.items():
                keys = [(b, f, w, layer) for layer in group for f in (2, 3)]
                required.update(keys)
                if all(hits.get(k) for k in keys):
                    ok.add((role, b, 3, str(w)))
    if set(hits) != required:
        raise ValueError('缺层、缺帧或意外分片宽度')
    return ok


def stats(times):
    if len(times) != len(ORDER) or min(times) <= 0:
        raise ValueError('交错计时缺失或非正')
    a, b = [[t for t, m in zip(times, ORDER) if m == side] for side in (0, 1)]
    gains = [sum(times[j] * (1 - 2*ORDER[j]) for j in range(i, i+4))/2
             for i in range(0, 24, 4)]
    # 每臂 12 个区间，最近秩 P95 为最大值。
    return (median(a), median(b), max(a), max(b), median(gains), sum(g > 0 for g in gains))


def report(diffs, measurements):
    planned = allowed(diffs)
    table = {}
    votes = defaultdict(list)
    for r in measurements:
        key = tuple(r[k] for k in KEY)
        role, b, frame, arm = key
        index = role in LAYERS
        if (key in table or r['ranks'] != 8 or r['errors'] or
                r['repeats'] != (16 if index else 4)):
            raise ValueError('重复、缺路或回放校验有误')
        if index:
            if key not in planned:
                raise ValueError('未通过两帧验证的索引分片不可计时')
        elif (role not in ('main', 'draft') or b not in (1, 2, 4, 8) or frame not in (2, 3)):
            raise ValueError('未知专家回放')
        a, c, p, q, gain, wins = stats([r[f'ns_{j}'] for j in range(24)])
        votes[role, b, arm].append(a > c and p > q and gain > 0 and wins >= 5)
        table[key] = (a, c, p, q, gain, wins)
    for role, count in (('main', 8), ('draft', 4)):
        arms = {arm for kind, _, _, arm in table if kind == role}
        if len(arms) != count or 'native' not in arms:
            raise ValueError('专家参数组不完整')
        planned.update((role, b, frame, v) for b in (1, 2, 4, 8)
                       for frame in (2, 3) for v in arms)
    if set(table) != planned:
        raise ValueError('缺少对照、会话档或帧')
    for key, row in sorted(table.items()):
        role, b, frame, arm = key
        yield [*key, *(x / 1000 for x in row[:5]), row[5], int(all(votes[role, b, arm]))]


if __name__ == '__main__':
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow(RESULT)
    writer.writerows(report(read('split_checks.csv', DIFF), read('split_times.csv', MEASURE)))
