"""保留完整共同窗口，分开核对首个发出间隔与随后间隔的贡献。"""
import csv
import sys

from memory import ROOT
from side_limits import MHC, INDEX, windows
from stream_rates import ORDER, rates


INPUT = ['run', 'case', 'first_ns']
HEADER = ('sessions run intervals forward_first_ms reverse_first_ms '
          'others_mean_ms inclusive_mean_ms total_ms').split()


def first_gaps():
    with (ROOT / 'ix_gaps.csv').open(newline='') as f:
        rows = csv.reader(f)
        if next(rows, None) != INPUT:
            raise ValueError('首间隔列不符')
        for row in rows:
            yield tuple(map(int, row))


def report(first):
    rows = list(windows('mhc', MHC)) + list(windows('ix', INDEX))
    # 使用共用的逐流校验，确保每个会话的起止和有效返回次数一致。
    if len(list(rates(rows))) != 30:
        raise ValueError('需要两轮完整计时')
    frames = {(x.run, x.case): x for x in rows if x.position == 1}
    gaps = {}
    for run, case, value in first:
        key = run, case
        if key not in frames or key in gaps or not 0 < value < frames[key].joint_ns:
            raise ValueError('首间隔错误或重复')
        gaps[key] = value
    if gaps.keys() != frames.keys():
        raise ValueError('缺少首间隔')
    a, b = MHC[256][1], INDEX[256][1]
    for j, size in enumerate(ORDER[:4]):
        cases = (5 + j, 12 - j)
        def signature(run):
            return [(x.case, x.position, x.intervals, x.joint_intervals, x.joint_tokens,
                     x.batch_accepted) for x in rows if x.run == run and x.case in cases]
        if signature(a) != signature(b):
            raise ValueError('两轮发出和接受计数不匹配')
        for run in (a, b):
            pair = [frames[run, c] for c in cases]
            if any(x.sessions != size or x.joint_intervals <= 1 for x in pair):
                raise ValueError('会话数或间隔数不符')
            starts = [gaps[run, c] for c in cases]
            n = sum(x.joint_intervals for x in pair)
            total = sum(x.joint_ns for x in pair)
            rest = total - sum(starts)
            yield [size, run, n, *(round(x / 1e6, 6) for x in (
                *starts, rest / (n - 2), total / n, total))]


if __name__ == '__main__':
    out = csv.writer(sys.stdout, lineterminator='\n')
    out.writerow(HEADER)
    out.writerows(report(first_gaps()))
