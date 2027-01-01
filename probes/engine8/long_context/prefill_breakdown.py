"""有界预填充的主流排他时间。只计算已插桩的分块，不拼接各段最慢路。"""
import csv
import math
from pathlib import Path
import sys

EXCLUSIVE = 'unassigned layer attn prep select sparse output ffn moe experts w1act w2 replay'.split()
SPLIT = ('c2_source', 'c2_other', 'c1', 'swa')


def load():
    with Path(__file__).with_name('prefill_chunks.csv').open() as f:
        for x in csv.DictReader(f):
            yield {k: (None if v == '' else float(v) if k.endswith('_us') else int(v))
                   for k, v in x.items()}


def audit(lines):
    data = {}
    for x in lines:
        n, k = x['input'], x['chunk']
        if n not in (131072, 524288) or not 0 < k <= n // 2048 or (n, k) in data:
            raise ValueError('分块重复或越界')
        data[n, k] = x
        last = n // 2048
        if x['tail_rows'] != (128 if k == last else 0):
            raise ValueError('有界回放行数有变')
        if x['detail'] != int(k in {3, last // 2, last - 2, last}):
            raise ValueError('采样位置不符')
        if not 0 < x['min_us'] <= x['median_us'] <= x['max_us'] < 1e8:
            raise ValueError('八路计时不符')
        for name, v in x.items():
            if name.endswith('_us') and name not in ('min_us', 'median_us', 'max_us'):
                if (v is not None) != bool(x['detail']) or (v is not None and (v < 0 or not math.isfinite(v))):
                    raise ValueError('诊断列异常')
        if not x['detail']:
            continue
        if abs(sum(x[k + '_us'] for k in EXCLUSIVE) - x['max_us']) > 0.01:
            raise ValueError('时间不守恒')
        for key in ('prep', 'select', 'sparse'):
            if abs(sum(x[f'{key}_{part}_us'] for part in SPLIT) - x[key + '_us']) > 0.01:
                raise ValueError('分层时间不符')
    if len(data) != 320:
        raise ValueError('分块不完整')
    return data


def breakdown(lines):
    data = audit(lines)
    for (n, k), x in sorted(data.items()):
        if not x['detail']:
            continue
        total = x['max_us']
        def fraction(*keys):
            return round(sum(x[key + '_us'] for key in keys) / total, 6)
        # 相邻两块也有外层事件。最后一块只执行 128 行尾层，不能与普通块对比。
        neighbor = ''
        if not x['tail_rows']:
            mean = (data[n, k - 1]['max_us'] + data[n, k + 1]['max_us']) / 2
            neighbor = round(total / mean, 6)
        yield [n, k, x['tail_rows'], round(total / 1000, 4), neighbor,
               fraction('select_c2_source'), fraction('sparse'), fraction('prep', 'output'),
               fraction('ffn', 'moe', 'experts', 'w1act', 'w2'),
               fraction('w1act', 'w2'), fraction('moe', 'experts')]


if __name__ == '__main__':
    out = csv.writer(sys.stdout, lineterminator='\n')
    out.writerow(('input chunk tail_rows max_ms relative_to_neighbors c2_select_share sparse_share '
                  'prep_and_output_share ffn_share w1act_and_w2_share moe_and_experts_exclusive_share').split())
    out.writerows(breakdown(load()))
