"""按批次和入口复算单会话图双算覆盖。批次并发数与实际回放的行数分开。"""
import csv
import sys
from collections import Counter

from memory import ROOT
from stream_rates import ORDER


FIELDS = ('case sessions input output graph_rows boundary sites workers replays '
          'site_calls differences nonfinite paired').split()
SUMMARY = ('graph_rows boundary sites replays_per_rank calls residual normalized '
           'post comb pre checked').split()
SITES = {(6, 'ffn'): 40, (6, 'attn'): 36, (5, 'ffn'): 3, (5, 'attn'): 2}


def read():
    with (ROOT/'mhc_coverage.csv').open(newline='') as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != FIELDS:
            raise ValueError('mHC 核验字段有误')
        for row in reader:
            yield {k: (v if k == 'boundary' else int(v)) for k, v in row.items()}


def report(rows):
    batches = (1, 1, 1, 1, 8, *ORDER)
    expected = {(i, *key) for i in range(len(batches)) for key in SITES}
    totals = Counter()
    frames = {}
    for r in rows:
        i, n, k = r['case'], r['graph_rows'], r['boundary']
        key = i, n, k
        if key not in expected:
            raise ValueError('未知或重复的捕获入口')
        expected.remove(key)
        runs = r['replays']
        if (r['sessions'] != batches[i] or r['input'] != (131072 if i else 128)
                or r['output'] != (256 if i else 64) or r['paired'] != batches[i]):
            raise ValueError('批次配置或逐流配对缺失')
        if (r['workers'] != 8 or r['sites'] != SITES[n, k]
                or not 0 < runs <= r['output'] or frames.setdefault((i, n), runs) != runs
                or r['site_calls'] != runs*8*r['sites'] or r['differences'] or r['nonfinite']):
            raise ValueError('回放数、差异数或非有限数有误')
        totals[n, k] += runs
    if expected:
        raise ValueError('未覆盖所有批次')
    for (n, k), sites in SITES.items():
        replays = totals[n, k]
        calls = replays*8*sites
        counts = [n*calls*d for d in (20480, 5120, 4, 16, 4)]
        yield [n, k, sites, replays, calls, *counts, sum(counts)]


if __name__ == '__main__':
    rows = list(report(read()))
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow(SUMMARY)
    writer.writerows(rows)
