"""保持混合投影和通信相同，对比开关共享专家多流的设备步。"""
import csv
import sys

from decode_clock import load
from projection_steps import mixed_counts
from stream_rates import load as streams
from wire_steps import compare


HEADER = ('sessions metric count mixed_mean_ms side_mean_ms mixed_p95_ms '
          'side_p95_ms mean_saved_ms p95_saved_ms').split()


def report():
    return compare(mixed_counts(list(streams())), load('projection_mixed_frames.csv'),
                   load('side_step_frames.csv'))


if __name__ == '__main__':
    rows = list(report())
    out = csv.writer(sys.stdout, lineterminator='\n')
    out.writerow(HEADER)
    out.writerows(rows)
