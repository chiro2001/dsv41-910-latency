"""固定混合投影和通信，依次比较共享专家多流与单会话图 mHC 融合。"""
import argparse
import csv
import sys

from decode_clock import load
from projection_steps import mixed_counts
from stream_rates import load as streams
from wire_steps import compare


HEADER = ('sessions metric count mixed_mean_ms side_mean_ms mixed_p95_ms '
          'side_p95_ms mean_saved_ms p95_saved_ms').split()


def report(mhc=False, dual=False):
    if mhc and dual:
        raise ValueError('每次只比较相邻两组')
    if dual:
        base, trial = 'mhc_step_frames.csv', 'dual_step_frames.csv'
    elif mhc:
        base, trial = 'side_step_frames.csv', 'mhc_step_frames.csv'
    else:
        base, trial = 'projection_mixed_frames.csv', 'side_step_frames.csv'
    return compare(mixed_counts(list(streams())), load(base), load(trial))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--mhc', action='store_true', help='在共享专家多流上比较单会话 mHC 融合')
    group.add_argument('--dual', action='store_true', help='固定单会话路径，再打开双会话 mHC 融合')
    args = parser.parse_args()
    rows = list(report(args.mhc, args.dual))
    out = csv.writer(sys.stdout, lineterminator='\n')
    before, after = ('mhc', 'dual') if args.dual else ('side', 'mhc') if args.mhc else ('mixed', 'side')
    out.writerow([s.replace('side_', after+'_').replace('mixed_', before+'_') for s in HEADER])
    out.writerows(rows)
