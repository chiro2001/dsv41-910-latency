"""用归约后的解码帧复算设备、主机与引擎返回三类时间。"""
from collections import defaultdict
import csv
from dataclasses import dataclass
from math import ceil
from statistics import mean, median
import sys

from memory import ROOT


PARTS = ('input target tail_verify verify post draft_pre query draft_tail exit').split()
HEADER = ['sessions', 'frame', 'span_ns', *(p + '_ns' for p in PARTS),
          'host_ns', 'interval_ns', 'host_interval_ns', 'emit_ns', 'control_ns']
RESULT = ['sessions', 'metric', 'count', 'mean_ms', 'median_ms', 'p95_ms']


@dataclass(frozen=True)
class Frame:
    sessions: int
    frame: int
    span: int
    parts: tuple
    host: int
    interval: int
    host_interval: int
    emit: int
    control: int

    def flatten(self):
        return [self.sessions, self.frame, self.span, *self.parts, self.host,
                self.interval, self.host_interval, self.emit, self.control]


def load(name='decode_frames.csv'):
    with (ROOT / name).open(newline='') as f:
        reader = csv.reader(f)
        if next(reader, []) != HEADER:
            raise ValueError('解码时标列不符')
        for row in reader:
            if len(row) != len(HEADER):
                raise ValueError('时标缺失')
            nums = list(map(int, row))
            yield Frame(*nums[:3], tuple(nums[3:-5]), *nums[-5:])


def summary(rows):
    cases = defaultdict(list)
    for f in rows:
        cases[f.sessions].append(f)
    if sorted(cases) != [1, 2, 4, 8]:
        raise ValueError('应覆盖四档独立会话')
    for b, entries in sorted(cases.items()):
        n = len(entries)
        if n < 11 or [f.frame for f in entries] != list(range(1, n + 1)):
            raise ValueError('帧数不足或不连续')
        for f in entries:
            if any(type(v) is not int or v < 0 for v in f.flatten()):
                raise ValueError('时长应为非负整数纳秒')
            if (len(f.parts) != len(PARTS) or sum(f.parts) != f.span
                    or min(f.span, f.host) <= 0):
                raise ValueError('同路分段和不等于整步或计时缺失')
            if f.frame == n:
                if any((f.interval, f.host_interval, f.emit, f.control)):
                    raise ValueError('末步没有后继')
            elif min(f.emit, f.control) <= 0:
                raise ValueError('共同返回间隔缺失')
            elif f.interval < f.span or f.host_interval < f.host:
                raise ValueError('相邻起点间隔不应小于本步范围')
        metrics = {k: [getattr(f, k) for f in entries] for k in ('span', 'host')}
        # 两类间隔各自按时间排序。不能把同一行的返回解释为本帧产生的 token。
        for k in ('interval', 'host_interval', 'emit', 'control'):
            metrics[k] = [getattr(f, k) for f in entries[:-1]]
        for k in ('emit', 'control'):
            metrics[k + '_after_first'] = metrics[k][1:]
        for i, part in enumerate(PARTS):
            metrics[part] = [f.parts[i] for f in entries]
        for name, values in metrics.items():
            p95 = sorted(values)[ceil(0.95 * len(values)) - 1]
            yield [b, name, len(values),
                   *(round(t / 1e6, 6) for t in (mean(values), median(values), p95))]


if __name__ == '__main__':
    result = list(summary(load()))
    out = csv.writer(sys.stdout, lineterminator='\n')
    out.writerow(RESULT)
    out.writerows(result)
