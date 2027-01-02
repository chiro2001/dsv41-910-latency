"""单会话合成检索的汇总，输入只包含位置、计数和配对标记。"""
from collections import defaultdict
import csv
import sys

from memory import ROOT


SIZES = (4096, 131072, 1048320)
FIELDS = ('input variant question offset cached sent calls drafts proposed verified accepted '
          'paired native_hit mixed_hit preemptions').split()
RESULT = ('input output total tests native_hits mixed_hits paired both_at_5pct '
          'both_at_50pct both_at_95pct').split()


def load():
    with (ROOT / 'retrieval.csv').open(newline='') as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != FIELDS:
            raise ValueError('字段不匹配')
        return [{k: int(v) for k, v in r.items()} for r in reader]


def summary(rows):
    by_input = defaultdict(dict)
    for r in rows:
        n, v, q = r['input'], r['variant'], r['question']
        if (n not in SIZES or v not in (0, 1) or q not in (0, 1, 2)
                or (v, q) in by_input[n] or set(r) != set(FIELDS)):
            raise ValueError('题目重复或未知')
        if (r['offset'] != (n//20, n//2, 19*n//20)[q] or r['cached'] != (n-128 if q else 0)
                or r['sent'] != 256 or r['preemptions'] or r['paired'] != 1):
            raise ValueError('位置、缓存、输出长度或配对错误')
        if not (0 <= r['accepted'] <= r['verified'] <= r['proposed'] == 5*r['drafts']
                and 0 < r['drafts'] < r['calls'] <= r['sent']
                and 0 <= r['accepted'] + r['calls'] - r['sent'] <= 5):
            raise ValueError('投机与实际发出数量不符')
        if r['native_hit'] not in (0, 1) or r['mixed_hit'] != r['native_hit']:
            raise ValueError('相同输出的评分不一致')
        by_input[n][v, q] = r['native_hit']
    for n in SIZES:
        group = by_input[n]
        if len(group) != 6:
            raise ValueError('每个长度需要两套问题各三题')
        both = [group[0, q] * group[1, q] for q in range(3)]
        hits = sum(group.values())
        yield (n, 256, n+256, len(group), hits, hits, len(group), *both)


if __name__ == '__main__':
    out = csv.writer(sys.stdout, lineterminator='\n')
    out.writerow(RESULT)
    out.writerows(summary(load()))
