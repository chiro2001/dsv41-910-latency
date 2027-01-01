"""检查 KV 图回放诊断的配对和覆盖。输入只含计数和形状。"""
import csv
from collections import defaultdict
from pathlib import Path
import sys


def rows(name):
    with Path(__file__).with_name(name).open() as f:
        for row in csv.DictReader(f):
            yield {k: int(v) for k, v in row.items()}


def coverage(lines):
    groups = defaultdict(dict)
    for line in lines:
        run, i = line['run'], line['case']
        if i in groups[run] or min(line.values()) < 0:
            raise ValueError('批次重复或出现负数')
        groups[run][i] = line
    if not groups:
        raise ValueError('缺失诊断')
    for run, cases in sorted(groups.items()):
        if set(cases) != set(range(28)):
            raise ValueError('批次不全')
        for i, x in cases.items():
            group, offset = divmod(i - 1, 9)
            sessions = 1 if i == 0 else (8, 1, 2, 4, 8, 8, 4, 2, 1)[offset]
            length = 128 if i == 0 else (8192, 131072, 524288)[group]
            out = 64 if i == 0 else (256 if group else (64 if offset else 32))
            if (x['input'], x['sessions'], x['output']) != (length, sessions, out):
                raise ValueError('与原生矩阵不同')
            if (x['matched_inputs'], x['matched_outputs'], x['same_counts']) != (sessions, sessions, 1):
                raise ValueError('输入、命中、输出或计数不符')
            if not 0 <= x['high'] <= x['valid'] or not x['valid']:
                raise ValueError('地址计数异常')
            for path in ('target', 'context', 'draft'):
                if x[path + '_ranks'] > min(8, x[path]):
                    raise ValueError('有效覆盖超过调用次数或路数')
        def total(k):
            return sum(x[k] for x in cases.values())
        hot = [x for i, x in cases.items() if i and (i - 1) % 9]
        yield [run, total('sessions'), total('same_counts'), 8 * len(hot),
               *(sum(x[p + '_ranks'] for x in hot) for p in ('target', 'context', 'draft')),
               *(total(p) for p in ('target', 'compressed', 'index', 'context', 'draft',
                                    'scale_fallback', 'context_fallback', 'draft_fallback',
                                    'eager', 'valid', 'ignored', 'high'))]


if __name__ == '__main__':
    out = csv.writer(sys.stdout, lineterminator='\n')
    out.writerow(('run matched_requests matched_batches hot_rank_cases target_covered '
                  'context_covered draft_covered target compressed index context draft '
                  'scale_fallback context_fallback draft_fallback eager valid ignored high').split())
    out.writerows(coverage(rows('kv_calls.csv')))
