"""从满员阶段的逐帧计数，复算每层何时首次出现顺序或索引成员差异。"""
import csv
import sys
from collections import defaultdict

from memory import ROOT


LAYERS = {4: (24, 28, 32, 36), 8: (2, 8, 14, 24, 28, 32, 36)}
FIELDS = 'sessions frame layer ranks positions lengths reordered_rows changed_rows replaced'.split()
RESULT = ('sessions layer frames first_difference bad_frames positions lengths '
          'reordered_rows changed_rows replaced').split()


def read():
    with (ROOT / 'index_frames.csv').open(newline='') as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != FIELDS:
            raise ValueError('表头错误')
        for item in reader:
            yield tuple(int(item[name]) for name in FIELDS)


def summary(rows):
    groups = defaultdict(dict)
    for record in rows:
        b, frame, layer, ranks, positions, lengths, order, changes, replaced = record
        if any(type(x) is not int or x < 0 for x in record):
            raise ValueError('计数必须是非负整数')
        if (b not in LAYERS or layer not in LAYERS[b] or ranks != 8
                or not 1 <= frame <= 44 or frame in groups[b, layer]):
            raise ValueError('层、参与路数或帧号错误')
        if lengths or order + changes > 6*b:
            raise ValueError('有效长度有差异或行数出界')
        if not changes <= replaced <= changes*512:
            raise ValueError('成员替换数与行数不匹配')
        if not order*2 + replaced <= positions <= (order+changes)*512:
            raise ValueError('位置差与行数不匹配')
        groups[b, layer][frame] = record[4:]
    for b, layers in LAYERS.items():
        for layer in layers:
            cells = groups[b, layer]
            if len(cells) != 44:
                raise ValueError('缺少满员帧')
            bad = [i for i, item in cells.items() if any(item)]
            yield (b, layer, len(cells), min(bad, default=0), len(bad),
                   *map(sum, zip(*cells.values(), strict=True)))


if __name__ == '__main__':
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow(RESULT)
    writer.writerows(summary(read()))
