"""固定 128K 热输入。逐流计算首末速度和共同返回速度，不推算设备执行时间。"""
import argparse
import csv
from collections import defaultdict
from dataclasses import dataclass, fields
import sys

from memory import ROOT

TARGET = {1: 600, 2: 400, 4: 200, 8: 150}
ORDER = (1, 2, 4, 8, 8, 4, 2, 1)


@dataclass(frozen=True)
class Stream:
    run: int
    limit: int
    case: int
    sessions: int
    position: int
    output: int
    intervals: int
    elapsed_ns: int
    joint_intervals: int
    joint_tokens: int
    joint_ns: int
    batch_accepted: int


COLUMNS = [f.name for f in fields(Stream)]
RESULT = ('run limit sessions position target_tps first_to_last_tps simultaneous_tps '
          'tokens_per_joint_interval joint_mean_ms joint_budget_ms').split()


def load(output=256):
    filename = {256: 'stream_windows.csv', 1024: 'stream_windows_1024.csv'}[output]
    with (ROOT / filename).open(newline='') as f:
        reader = csv.reader(f)
        if next(reader, []) != COLUMNS:
            raise ValueError('逐流记录列不符')
        for row in reader:
            point = Stream(*map(int, row))
            if point.output != output:
                raise ValueError('实发统计混入其他输出长度')
            yield point


def check(batch):
    """限同时首发、其后每次均返回直至各自完成的密集序列。"""
    first = batch[0]
    b = first.sessions
    if b not in TARGET or [x.position for x in batch] != list(range(1, b + 1)):
        raise ValueError('入队位置不完整')
    if first.limit < 131072 + first.output or first.output not in (256, 1024):
        raise ValueError('上下文或输出长度错误')
    n = first.output - 1
    for x in batch:
        if any(getattr(x, k) != getattr(first, k) for k in (
                'run', 'limit', 'case', 'sessions', 'output', 'joint_intervals',
                'joint_ns', 'batch_accepted')):
            raise ValueError('同一批次记录不一致')
        j = x.joint_intervals
        tail = x.intervals - j
        if not (0 < j <= x.intervals and 0 < x.joint_ns <= x.elapsed_ns
                and (tail == 0) == (x.elapsed_ns == x.joint_ns)
                and j <= x.joint_tokens <= min(6*j, n)
                and tail <= n - x.joint_tokens <= 6*tail):
            raise ValueError('不满足 K5 的逐流返回边界')
    if first.joint_ns != min(x.elapsed_ns for x in batch):
        raise ValueError('共同窗口未到最早结束时刻')
    drafts = sum(x.intervals for x in batch)
    # 引擎可在最后一次验证后丢弃超过输出上限的 token。
    if not (0 <= first.batch_accepted <= 5*drafts
            and 0 <= first.batch_accepted + drafts - n*b <= 5*b):
        raise ValueError('实发量与批次接受总数不符')


def rates(entries):
    runs = defaultdict(lambda: defaultdict(list))
    for x in entries:
        runs[x.run][x.case].append(x)
    if not runs:
        raise ValueError('缺少测量')
    for run, cases in sorted(runs.items()):
        if len({(x.limit, x.output) for batch in cases.values() for x in batch}) != 1:
            raise ValueError('同一次运行的长度配置发生变化')
        ordered = [sorted(cases[c], key=lambda x: x.position) for c in sorted(cases)]
        if tuple(batch[0].sessions for batch in ordered) != ORDER:
            raise ValueError('应有正反序各四档')
        for batch in ordered:
            check(batch)
        for a, b in zip(ordered[:4], ordered[::-1]):
            for x, y in zip(a, b):
                if any(getattr(x, k) != getattr(y, k) for k in (
                        'intervals', 'joint_intervals', 'joint_tokens', 'batch_accepted')):
                    raise ValueError('正反序的返回或接受计数变化')
                joint = x.joint_ns + y.joint_ns
                target = TARGET[x.sessions]
                tokens = x.joint_tokens / x.joint_intervals
                values = (2e9*(x.output-1)/(x.elapsed_ns+y.elapsed_ns),
                          2e9*x.joint_tokens/joint, tokens,
                          joint/(2e6*x.joint_intervals), tokens*1000/target)
                yield [run, x.limit, x.sessions, x.position, target,
                       *(round(v, 6) for v in values)]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=int, choices=(256, 1024), default=256,
                        help='选择每条流的实际输出长度，默认 256')
    args = parser.parse_args()
    out = csv.writer(sys.stdout, lineterminator='\n')
    out.writerow(RESULT)
    out.writerows(rates(load(args.output)))
