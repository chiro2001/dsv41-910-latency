"""比较保持投影不变、仅小批主图改变通信的两组设备时标。"""
import csv
import sys

from decode_clock import load, summary
from projection_steps import mixed_counts
from stream_rates import load as streams


HEADER = ('sessions metric count mixed_mean_ms wire_mean_ms mixed_p95_ms '
          'wire_p95_ms mean_saved_ms p95_saved_ms').split()


def compare(sizes, base, trial):
    def metrics(frames):
        return {(b, k): (n, avg, hi) for b, k, n, avg, _, hi in summary(frames)}

    old, new = metrics(base), metrics(trial)
    for b in (1, 2, 4, 8):
        for k in ('span', 'target', 'query', 'interval', 'emit'):
            n = sizes[b] - int(k in ('interval', 'emit'))
            a, x, p = old[b, k]
            c, y, q = new[b, k]
            if n != a or n != c:
                raise ValueError('两次时标与共同发出帧数不符')
            yield (b, k, n, x, y, p, q, round(x-y, 6), round(p-q, 6))


if __name__ == '__main__':
    rows = list(compare(mixed_counts(list(streams())), load('projection_mixed_frames.csv'),
                        load('wire_step_frames.csv')))
    out = csv.writer(sys.stdout, lineterminator='\n')
    out.writerow(HEADER)
    out.writerows(rows)
