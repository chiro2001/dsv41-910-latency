"""固定总长快测与生成请求的滑窗预读机会。只计算逻辑条件，不推定物理页或运行收益。"""
import csv
from pathlib import Path

from verify import require, table

PAGE = 128
T = 6
SHAPES = (128, 192, 319, 2048, 2112, 2239)


def opportunities(total):
    """六行中已有完整窗口、且窗口起始页与本步末页相邻的行数。"""
    require(type(total) is int and total >= T, total)
    last_page = (total - 1) // PAGE
    return sum(end >= PAGE and (end - PAGE) // PAGE + 1 == last_page
               for end in range(total - T + 1, total + 1))


def envelope(prompt, intervals, upper_offset):
    # 每步至少推进一项。上界内每个位置至多经历一次，取损失最大的若干位置。
    require(prompt in (128, 2048) and type(intervals) is int and intervals > 0, prompt)
    require(type(upper_offset) is int and upper_offset >= intervals + T - 1, upper_offset)
    losses = [T - opportunities(prompt + i) for i in range(T, upper_offset + 1)]
    return T * intervals - sum(sorted(losses, reverse=True)[:intervals])


def coverage(folder):
    req = table(folder, 'requests.csv',
                'run length seed intervals mean_ms p95_ms drafts accepted_draft_tokens ttft_ms')
    counts = {(r['run'], r['length'], r['seed']): r['intervals']
              for r in req if r['run'] in (2005, 2006)}
    totals = {}
    with (folder / 'position-envelope-2006.csv').open() as f:
        source = csv.DictReader(f)
        require(source.fieldnames == 'run prompt seed intervals min_upper_offset max_upper_offset'.split(),
                '所需字段不匹配')
        for row in source:
            run, p, seed, n, lo, hi = map(int, row.values())
            require(counts.pop((run, p, seed), None) == n and T <= lo <= hi < 256, row)
            eligible, possible = totals.get((run, p), (0, 0))
            totals[run, p] = eligible + envelope(p, n, hi), possible + n * T
    require(not counts and set(totals) == {(r, p) for r in (2005, 2006) for p in (128, 2048)}, counts)
    return totals


if __name__ == '__main__':
    for length in SHAPES:
        print(length, opportunities(length), '/', T)
    for key, (ok, total) in coverage(Path(__file__).resolve().parent).items():
        print(*key, ok, total, f'{ok / total:.2%}')
