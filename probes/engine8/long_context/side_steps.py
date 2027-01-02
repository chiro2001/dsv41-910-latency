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


def report(mhc=False):
    base, trial = ('side_step_frames.csv', 'mhc_step_frames.csv') if mhc else (
        'projection_mixed_frames.csv', 'side_step_frames.csv')
    return compare(mixed_counts(list(streams())), load(base), load(trial))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mhc', action='store_true', help='在共享专家多流上比较 mHC 融合')
    args = parser.parse_args()
    rows = list(report(args.mhc))
    out = csv.writer(sys.stdout, lineterminator='\n')
    out.writerow([s.replace('side_', 'mhc_').replace('mixed_', 'side_') for s in HEADER]
                 if args.mhc else HEADER)
    out.writerows(rows)
