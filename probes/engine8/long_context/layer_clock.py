"""对同一帧同一路的图内标记求和，核对嵌套关系与整图事件。"""
from collections import defaultdict
import csv
import sys

from memory import ROOT

SAMPLES = {0, 2, 3, 9, 14, 19, 20, 39}
CORE = ['front', 'ffn', 'post', 'between']
DETAIL = 'attn prepare index sparse moe expert dispatch up down combine'.split()
FIELDS = ['sessions', 'layer', 'frames', 'body_ticks', 'target_ns', *CORE, *DETAIL]
COLUMNS = ('sessions region layers frames sum_mean_ms share_pct').split()
TICKS_PER_US = 49.96212


def read():
    with (ROOT / 'layer_ticks.csv').open(newline='') as f:
        rows = csv.DictReader(f)
        if rows.fieldnames != FIELDS:
            raise ValueError('列不符')
        for row in rows:
            yield {k: int(v) for k, v in row.items()}


def check(entries):
    if sorted(r['layer'] for r in entries) != list(range(40)):
        raise ValueError('需要逐层覆盖 40 层')
    if len({(r['body_ticks'], r['target_ns']) for r in entries}) != 1:
        raise ValueError('整图参考不一致')
    for r in entries:
        if (set(r) != set(FIELDS) or r['frames'] != 32
                or any(type(x) is not int or x < 0 for x in r.values())
                or min(r['target_ns'], r['body_ticks'], r['front'], r['ffn'], r['post']) == 0):
            raise ValueError('帧数或计数无效')
        if (r['layer'] == 39) != (r['between'] == 0):
            raise ValueError('层间边界缺失或越界')
        if r['layer'] not in SAMPLES:
            if any(r[k] for k in DETAIL):
                raise ValueError('无细分时标的层不能填入耗时')
            continue
        if min(r[k] for k in DETAIL) <= 0:
            raise ValueError('采样层缺数据')
        if not (r['front'] > r['attn'] > r['prepare'] + r['index'] + r['sparse']
                and r['ffn'] > r['moe'] > r['expert']
                > r['dispatch'] + r['up'] + r['down'] + r['combine']):
            raise ValueError('采样区间没有正确嵌套')
    if sum(r[k] for r in entries for k in CORE) != entries[0]['body_ticks']:
        raise ValueError('整图计数与分段不守恒')


def summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r['sessions']].append(r)
    if sorted(groups) != [1, 2, 4, 8]:
        raise ValueError('缺失会话档位')
    for b, group in sorted(groups.items()):
        check(group)
        first = group[0]
        n = first['frames']
        scale = 1 / (TICKS_PER_US * 1000 * n)
        body = first['body_ticks'] * scale
        ref = first['target_ns'] / (1e6 * n)
        yield [b, 'target_event', 40, n, round(ref, 6), '']
        yield [b, 'body', 40, n, round(body, 6), 100.0]
        for name in CORE + DETAIL:
            time = sum(r[name] for r in group) * scale
            covered = len(SAMPLES) if name in DETAIL else (39 if name == 'between' else 40)
            yield [b, name, covered, n, round(time, 6), round(time * 100 / body, 4)]


if __name__ == '__main__':
    result = list(summarize(read()))
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow(COLUMNS)
    writer.writerows(result)
