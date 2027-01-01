"""从脱敏的请求计数复核上下文边界。不能代替内容质量与位置正确性检查。"""
import csv

from memory import ROOT
from pool import blocks, POOL_BLOCK_BYTES


def check(rows):
    if len(rows) != 3:
        raise ValueError('需要预留前瞻、到达上限和复用三次记录')
    limit = 1 << 20
    for index, r in enumerate(rows):
        n = r['input']
        if (r['limit'] != limit or r['requested'] != 256
                or r['sent'] != r['requested'] or r['received_input'] != n
                or n+r['sent'] != limit - (6 if index == 0 else 0)):
            raise ValueError('输入、实发或总长度错误')
        if (not 0 <= r['cached'] < n or r['preemptions'] or r['length_stop'] != 1
                or (index == 0 and r['cached']) or (index == 2 and not r['cached'])):
            raise ValueError('缓存、结束条件或抢占记录错误')
        if not (0 < r['accepted'] <= r['verified'] <= r['draft_tokens'] == r['drafts']*5
                and 1 < r['returns'] <= r['sent'] <= 1 + 6*(r['returns']-1)):
            raise ValueError('投机或返回计数错误')
        if not (r['drafts'] <= r['returns']-1
                and 0 <= r['accepted'] + r['returns'] - r['sent'] <= 5):
            raise ValueError('实发量与接受数不一致')
    a, b = rows[-2:]
    if (a['run'] != b['run'] or a['run'] != rows[0]['run']
            or len({x['case'] for x in rows}) != 3 or b['same_input'] != 1):
        raise ValueError('没有在同一次运行中复用相同的输入')
    return dict(total=limit, blocks_per_session=blocks(limit),
                pool_bytes_per_session=blocks(limit)*POOL_BLOCK_BYTES,
                same_output=b['same_output'] == 1,
                same_counters=all(a[k] == b[k] for k in (
                    'drafts', 'draft_tokens', 'verified', 'accepted')))


if __name__ == '__main__':
    with (ROOT / 'context_edge.csv').open(newline='') as f:
        print(check([{k: int(v) for k, v in r.items()} for r in csv.DictReader(f)]))
