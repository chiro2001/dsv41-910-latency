"""复核长输出的两类尾段。使用真实图计数，不把原生即时调用计入双算。"""
import csv
import sys

from decode_clock import load, summary, RESULT
from memory import ROOT
from stream_rates import ORDER, load as streams, rates


FIELDS = ('case sessions input cached sent returns drafts verified accepted paired '
          'target_graphs query_graphs last_skip last_sent partial remaining eager_calls '
          'target_rows draft_rows errors').split()


def read():
    with (ROOT / 'projection_1024.csv').open(newline='') as f:
        src = csv.DictReader(f)
        if src.fieldnames != FIELDS:
            raise ValueError('覆盖表字段不符')
        for row in src:
            yield {key: int(v) for key, v in row.items()}


def check(data, reference):
    records = list(data)
    base = [x for x in reference if x.run == 3218]
    list(rates(base))
    if [r['case'] for r in records] != list(range(5, 15)):
        raise ValueError('需要八批热请求和两批满长请求')
    sizes = {}
    for i, (b, r) in enumerate(zip((*ORDER, 1, 1), records), 5):
        if (set(r) != set(FIELDS) or any(type(v) is not int or v < 0 for v in r.values())
                or r['sessions'] != b or r['paired'] != b or r['sent'] != 1024
                or r['errors'] or not 1 <= r['last_sent'] <= 6
                or not 0 < r['accepted'] <= r['verified'] <= 5*r['drafts']):
            raise ValueError('输入、配对、实发或位型核验失败')
        t, q = r['target_graphs'], r['query_graphs']
        if i <= 12:
            batch = [x for x in base if x.case == i]
            if (r['input'] != 131072 or r['cached'] != 130944
                    or r['partial'] or r['remaining'] or r['eager_calls']
                    or len(batch) != b or any(x.sessions != b or x.output != 1024
                                              or x.limit != 1048576 for x in batch)):
                raise ValueError('128K 纯解码条件不符')
            joint = batch[0].joint_intervals + 1
            tail = max(x.intervals for x in batch) + 1 - joint
            # 这组请求最先完成的流退出后，只剩一条流。
            if (sizes.setdefault(b, joint) != joint or r['returns'] != joint + tail
                    or t != r['returns'] or b*(joint-1)+tail != r['drafts']
                    or r['drafts'] != sum(x.intervals for x in batch)
                    or r['verified'] != 5*r['drafts']
                    or r['accepted'] != batch[0].batch_accepted):
                raise ValueError('图回放与实发量不符')
            # 仅核验此批次最后一次调度的 skip_drafts，其他批次不能按余量猜测。
            if (r['last_skip'] != int(r['last_sent'] <= 2) or q != t + 1 - r['last_skip']
                    or (r['last_skip'] and not tail)):
                raise ValueError('末段查询图与调度不符')
            target_units = (joint*b if b < 8 else 0) + tail
            draft_units = (joint+1)*b + tail - r['last_skip']
        else:
            # 这两条各有一次原生短步，仍有一枚可发出的 token。
            w = r['partial']
            if (r['input'] + r['sent'] != 1 << 20 or r['cached'] != (0 if i == 13 else r['input']-128)
                    or not 1 <= w <= 5 or r['remaining'] != 1 or r['eager_calls'] != 40
                    or r['returns'] != t+2 or r['drafts'] != t+int(w > 1)
                    or r['verified'] != 5*t+w-1 or r['last_skip'] or q != t+2
                    or r['last_sent'] > w or r['accepted']+r['returns'] != r['sent']):
                raise ValueError('上下文末端位置、验证或原生短步不符')
            target_units, draft_units = t, q
        if r['target_rows'] != target_units*40*6*6 or r['draft_rows'] != draft_units*3*5*3:
            raise ValueError('有效专家行数不符')
    return sizes


def times(data, reference, frames):
    sizes = check(data, reference)
    result = list(summary(frames))
    for b, name, n, *_ in result:
        if name in ('span', 'target', 'query') and sizes[b] != n:
            raise ValueError('设备时标与全员图数量不同')
    return result


if __name__ == '__main__':
    rows = times(read(), streams(1024), load('projection_1024_frames.csv'))
    out = csv.writer(sys.stdout, lineterminator='\n')
    out.writerow(RESULT)
    out.writerows(rows)
