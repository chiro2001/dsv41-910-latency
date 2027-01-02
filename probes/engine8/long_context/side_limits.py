"""按输出长度复核多流、mHC 和索引投影接管的 1M 边界和 128K 逐流速度。"""
import argparse
import csv
import sys

from memory import ROOT
from paired_limits import read, report, COLUMNS
from stream_rates import COLUMNS as FIELDS, RESULT, Stream, load, rates


PAIRS = {256: (3201, 3249), 1024: (3218, 3250)}


MHC = {256: (3201, 3258)}
INDEX = {256: (3201, 3268)}


def windows(prefix='side', pairs=PAIRS):
    with (ROOT/f'{prefix}_windows.csv').open(newline='') as f:
        reader = csv.reader(f)
        if next(reader, None) != FIELDS:
            raise ValueError('逐流列不一致')
        for row in reader:
            if len(row) != len(FIELDS):
                raise ValueError('记录不完整')
            x = Stream(*map(int, row))
            if x.output not in pairs or x.run != pairs[x.output][1]:
                raise ValueError('多流运行与输出长度不符')
            yield x


def evaluate(edges, data, pairs=PAIRS):
    points = list(data)

    def paired(k):
        native = pairs[k][0]
        return [x for x in load(k) if x.run == native] + [x for x in points if x.output == k]

    summary = list(report(edges, paired, pairs))
    return summary, list(rates(points))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--streams', action='store_true', help='列出候选的每条流')
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--mhc', action='store_true', help='核对单会话图的 mHC 接管结果')
    group.add_argument('--index', action='store_true', help='核对四档索引投影接管结果')
    args = parser.parse_args()
    prefix, pairs = ('mhc', MHC) if args.mhc else ('side', PAIRS)
    if args.index:
        prefix, pairs = 'ix', INDEX
    summary, streams = evaluate(read(prefix+'_limits.csv'), windows(prefix, pairs), pairs)
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow(RESULT if args.streams else [s.replace('mixed', prefix) for s in COLUMNS])
    writer.writerows(streams if args.streams else summary)
