"""验证两种分段方案的覆盖和完整请求门槛。"""
import csv
from pathlib import Path
import sys

COLUMNS = ('run variant copies limit stages ranges hash_values hash_diff compared_fields c2_half_calls '
           'c2_tiles drafts proposed verified accepted first_output first_emission').split()


def load():
    with Path(__file__).with_suffix('.csv').open(encoding='utf-8') as f:
        return list(csv.DictReader(f))


def compare(rows):
    if len(rows) != 4:
        raise ValueError('缺少控制或候选')
    control = None
    for i, variant in enumerate(('history', 'history_c2')):
        counts = []
        for j, size in enumerate((2048, 4096)):
            raw = rows[2*i+j]
            if raw.get('variant') != variant or set(raw) != set(COLUMNS):
                raise ValueError('分组或字段异常')
            values = [int(raw[k]) for k in COLUMNS if k != 'variant']
            expected = [3166, 8, size, 419, 419*4096//128, 131072*2*3*8, 0, 7,
                        3*64*i*j, 3*6*1024*i]
            if values[:len(expected)] != expected:
                raise ValueError('模型或索引覆盖异常')
            drafts, proposed, verified, accepted, first, emission = values[len(expected):]
            if not (0 < drafts*5 == proposed == verified and 0 <= accepted <= verified):
                raise ValueError('投机计数异常')
            if not (-1 <= first < 256 and -1 <= emission < 256):
                raise ValueError('差异下标越界')
            counts.append((drafts, accepted))
            if j == 0:
                if first != -1 or emission != -1 or control not in (None, counts[0]):
                    raise ValueError('原生对照变化')
                control = counts[0]
        same = first == emission == -1 and counts[0] == counts[1]
        yield [variant, counts[0][1], counts[1][1], first, emission, int(same)]


if __name__ == '__main__':
    w = csv.writer(sys.stdout, lineterminator='\n')
    w.writerow('variant control_accepted accepted first_output first_emission request_matched'.split())
    w.writerows(compare(load()))
