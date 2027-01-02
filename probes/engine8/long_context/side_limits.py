"""按输出长度检查多流版本的 1M 边界和 128K 逐流速度。"""
import argparse
import csv
import sys

from memory import ROOT
from paired_limits import read, report, COLUMNS
from stream_rates import COLUMNS as FIELDS, RESULT, Stream, load, rates


PAIRS = {256: (3201, 3249), 1024: (3218, 3250)}


def windows():
    with (ROOT/'side_windows.csv').open(newline='') as f:
        reader = csv.reader(f)
        if next(reader, None) != FIELDS:
            raise ValueError('逐流列不一致')
        for row in reader:
            if len(row) != len(FIELDS):
                raise ValueError('记录不完整')
            x = Stream(*map(int, row))
            if x.output not in PAIRS or x.run != PAIRS[x.output][1]:
                raise ValueError('多流运行与输出长度不符')
            yield x


def evaluate(edges, data):
    points = list(data)

    def paired(k):
        native = PAIRS[k][0]
        return [x for x in load(k) if x.run == native] + [x for x in points if x.output == k]

    summary = list(report(edges, paired, PAIRS))
    return summary, list(rates(points))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--streams', action='store_true', help='列出候选的每条流')
    args = parser.parse_args()
    summary, streams = evaluate(read('side_limits.csv'), windows())
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow(RESULT if args.streams else [s.replace('mixed', 'side') for s in COLUMNS])
    writer.writerows(streams if args.streams else summary)
