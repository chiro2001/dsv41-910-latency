"""用同一批原生请求对应的逐流帧数，核对两个通信候选实际经过了多少有效位置。"""
from collections import Counter
from itertools import product
import csv
import sys

from memory import ROOT
from projection_steps import coverage, read as checks
from stream_rates import load as streams


FIELDS = ('case sessions bucket ranks layers frames matched active_rows received_rows '
          'output_diff padding_nonzero nonfinite group_diff mapping_diff w2_diff').split()
SUMMARY = ('bucket cases frames active_rows received_rows output_bf16 w2_bf16').split()


def read():
    with (ROOT / 'wire_graph.csv').open(newline='') as f:
        rows = csv.DictReader(f)
        if rows.fieldnames != FIELDS:
            raise ValueError('核验列不匹配')
        for row in rows:
            yield {k: int(v) for k, v in row.items()}


def report(records, baseline, reference):
    baseline = list(baseline)
    coverage(baseline, reference)
    pending = set(product(range(len(baseline)), (1, 2)))
    totals = {1: Counter(), 2: Counter()}
    cold = 0
    for r in records:
        if set(r) != set(FIELDS) or any(type(v) is not int or v < 0 for v in r.values()):
            raise ValueError('非法计数')
        i, b = r['case'], r['bucket']
        if (i, b) not in pending:
            raise ValueError('重复或不支持的批次')
        pending.remove((i, b))
        base = baseline[i]
        n, f = base['sessions'], r['frames']
        if (r['ranks'] != 8 or r['layers'] != 40 or r['sessions'] != n or r['matched'] != n
                or any(r[k] for k in FIELDS[9:])):
            raise ValueError('缺路、层数不符、请求或位型不同')
        if r['active_rows'] != f*b*6*40 or r['received_rows'] != r['active_rows']*6:
            raise ValueError('有效查询或路由行数不符')
        if i == 4:
            cold += r['received_rows']
        else:
            expected = base['joint_frames'] if n == b else 0
            if b == 1:
                expected += base['tail_frames']
            if f != expected:
                raise ValueError('与全员帧和单流尾部不匹配')
        if f:
            totals[b].update(cases=1, frames=f, active=r['active_rows'], received=r['received_rows'])
    if pending or cold != baseline[4]['target_rows']:
        raise ValueError('缺少批次或冷混合主图接收行数不符')
    for b, v in totals.items():
        yield [b, v['cases'], v['frames'], v['active'], v['received'], 5120*v['active'], 5120*v['received']]


if __name__ == '__main__':
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow(SUMMARY)
    writer.writerows(report(read(), checks(), list(streams())))
