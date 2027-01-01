"""核对完整图与上下文末端的原生短步，按实际验证数检查 K5。"""
import csv
import sys

import context_edge
import context_repeat
from memory import ROOT


FIELDS = ('case input temperature cached sent paired drafts verified accepted '
          'target_graphs draft_graphs native_calls_per_rank min_remaining max_remaining '
          'short_1 short_2 short_3 short_4 short_5 bit_errors').split()
RESULT = ('case input temperature cached full_target full_draft short_steps '
          'short_rows short_spec scheduled_spec verified compared_bf16').split()


def references():
    rows = list(context_repeat.load())
    list(context_repeat.check(rows))
    with (ROOT / 'context_edge.csv').open(newline='') as f:
        edge = [{k: int(v) for k, v in x.items()} for x in csv.DictReader(f)]
    context_edge.check(edge)
    rows.sort(key=lambda x: (x['input'], -x['temperature'], x['order']))
    return rows + [dict(edge[0], temperature=1)]


def verify(records, refs):
    if len(records) != 13 or len(refs) != 13:
        raise ValueError('需要两个输入长度、两种采样方式的冷热记录和预留六位置的对照')
    for i, (x, ref) in enumerate(zip(records, refs), 1):
        if (set(x) != set(FIELDS) or any(type(v) is not int or v < 0 for v in x.values())
                or x['case'] != i or x['paired'] != 1 or x['bit_errors']):
            raise ValueError('记录、配对或逐位核验错误')
        if any(x[k] != ref[k] for k in ('input', 'temperature', 'cached', 'sent',
                                         'drafts', 'verified', 'accepted')):
            raise ValueError('参考输入、发出或投机计数不同')
        t, d = x['target_graphs'], x['draft_graphs']
        widths = [x[f'short_{j}'] for j in range(1, 6)]
        short = sum(bool(w) for w in widths)
        if (not 1 <= t or not 1 <= d or any(w > 5 for w in widths)
                or any(not w for w in widths[:short]) or x['native_calls_per_rank'] != short*40):
            raise ValueError('完整图与原生短步计数不符')
        spec = sum(widths) - short
        limits = x['min_remaining'], x['max_remaining']
        if x['input'] + x['sent'] == 1 << 20:
            # 元素计数对应图内 BF16 输出，原生短步不计入逐位覆盖。
            if (not short or limits != (1, 1) or t+short != ref['returns']-1
                    or t + sum(w > 1 for w in widths) != x['drafts']
                    or 5*t + spec != x['verified'] or d not in (t+short, t+short+1)):
                raise ValueError('末端剩余位置或实际验证计数不符')
        elif (1 << 20) - x['input'] - x['sent'] == 6:
            # 本对照另调度一次 T2。原生计数只验证了此前的完整 T6。
            if (widths != [2, 0, 0, 0, 0] or limits != (1, 1)
                    or d != t+1 or t != ref['returns']-1
                    or t != x['drafts'] or 5*t != x['verified']):
                raise ValueError('预留六位置的调度与实际验证不符')
        elif (short or limits != (0, 0) or t != x['drafts']+1 or d != t+1
              or x['verified'] != 5*x['drafts']):
            raise ValueError('常规请求不应触发原生短步')
        elements = (t*40*6*6 + d*3*5*3)*5120
        yield [i, x['input'], x['temperature'], x['cached'], t, d,
               short, sum(widths), spec, 5*t + spec, x['verified'], elements]


def load():
    with (ROOT / 'context_tail.csv').open(newline='') as f:
        data = csv.DictReader(f)
        if data.fieldnames != FIELDS:
            raise ValueError('列不符')
        return [{k: int(v) for k, v in r.items()} for r in data]


if __name__ == '__main__':
    result = list(verify(load(), references()))
    out = csv.writer(sys.stdout, lineterminator='\n')
    out.writerow(RESULT)
    out.writerows(result)
