"""核对同一上下文上限下的冷请求、命中和再次命中。"""
import csv
import sys

from memory import ROOT


SPEC = ['drafts', 'proposed', 'verified', 'accepted']
COLUMNS = ['run', 'input', 'temperature', 'order', 'cached', 'requested', 'sent',
           'length_stop', 'preemptions', 'same_prompt', 'first_diff_vs_previous',
           'matched_prior', 'returns', *SPEC]
SUMMARY = ['input', 'temperature', 'total_positions', 'first_cold_hot_difference',
           'cold_accepted', 'hot_accepted', 'same_cold_hot_spec', 'hot_repeat_matches']


def load():
    with (ROOT / 'context_repeat.csv').open(newline='') as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != COLUMNS:
            raise ValueError('列不符')
        for row in reader:
            yield {k: int(v) for k, v in row.items()}


def check(entries):
    groups = {}
    runs = set()
    for row in entries:
        if set(row) != set(COLUMNS) or any(type(x) is not int for x in row.values()):
            raise ValueError('应为完整整数记录')
        runs.add(row['run'])
        n, t, i = row['input'], row['temperature'], row['order']
        if n not in (131072, 1048320) or t not in (0, 1) or i not in (0, 1, 2):
            raise ValueError('未知长度、温度或顺序')
        if (row['requested'] != 256 or row['sent'] != 256 or row['length_stop'] != 1
                or row['preemptions'] != 0 or row['same_prompt'] != 1
                or row['cached'] != (n-128 if i else 0)):
            raise ValueError('长度、请求或前缀条件有误')
        # 只有温度为 1 的请求有先前同条件原生记录。
        if row['matched_prior'] != (1 if t else -1):
            raise ValueError('跨次同条件复核未通过或缺失')
        diff = row['first_diff_vs_previous']
        if (i == 0 and diff != -1) or (i > 0 and not 0 <= diff <= 256):
            raise ValueError('首差位置越界')
        rounds, proposed, verified, accepted = (row[k] for k in SPEC)
        if not (1 <= rounds <= 255 and proposed == 5*rounds and 0 <= accepted <= verified <= proposed):
            raise ValueError('K5 计数错误')
        if n == 131072 and (verified != proposed or not 255 <= accepted+rounds <= 260):
            raise ValueError('128K 计数与实发不符')
        # 128K 温度 1 的单请求用 generate，没有安装分次返回观察器。
        count = row['returns']
        if n == 131072 and t == 1:
            if count != -1:
                raise ValueError('单请求无分次返回记录')
        elif not (rounds < count <= 256 <= 1 + 6*(count-1)
                  and 0 <= count + accepted - 256 <= 5):
            raise ValueError('实发、接受和返回次数不符')
        group = groups.setdefault((n, t), {})
        if i in group:
            raise ValueError('请求重复')
        group[i] = row
    if len(groups) != 4 or len(runs) != 1:
        raise ValueError('缺少长度或温度对照，或混合了多次运行')
    for (n, t), group in sorted(groups.items()):
        if sorted(group) != [0, 1, 2]:
            raise ValueError('缺少冷请求或热复测')
        cold, hot, repeat = (group[i] for i in range(3))
        same_spec = all(cold[k] == hot[k] for k in SPEC)
        if repeat['first_diff_vs_previous'] or any(hot[k] != repeat[k] for k in SPEC):
            raise ValueError('同条件热复测无法配对')
        yield [n, t, n+256, hot['first_diff_vs_previous'], cold['accepted'],
               hot['accepted'], int(same_spec), 1]


if __name__ == '__main__':
    results = list(check(load()))
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow(SUMMARY)
    writer.writerows(results)
