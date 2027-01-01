"""Compare sampled process maxima and physical headroom on the same devices."""
import csv
from memory import ROOT, GIB, compare


def read():
    with (ROOT / 'peaks.csv').open(newline='') as f:
        rows = list(csv.DictReader(f))
    if {r['run'] for r in rows} != {'3062', '3064'}:
        raise ValueError('unexpected build pair')
    for r in rows:
        if (int(r['ticks']) < 100 or int(r['idle_mib']) >= int(r['hbm_mib'])
                or int(r['hbm_mib']) + int(r['free_mib']) != 65536
                or float(r['max_gap_ms']) < float(r['median_gap_ms'])
                or not 0 < float(r['process_peak_s']) <= int(r['ticks']) * float(r['max_gap_ms']) / 1000):
            raise ValueError('invalid high-water sample')
    return [[r for r in rows if r['run'] == n] for n in ('3062','3064')]


def summary():
    a, b = read()
    growth, free = compare(a, b)
    def maximum(rows):
        return max(int(x['process_bytes']) for x in rows) / GIB
    base = {int(r['die']): int(r['process_bytes']) for r in a}
    excess = max(int(r['process_bytes']) - 1.02 * base[int(r['die'])] for r in b)
    return dict(first_gib=maximum(a), second_gib=maximum(b), growth_pct=growth * 100,
                first_free_mib=min(int(r['free_mib']) for r in a), second_free_mib=free,
                excess_mib=excess / 2**20, largest_sampling_gap_ms=max(float(r['max_gap_ms']) for r in a + b))


if __name__ == '__main__':
    for k,v in summary().items():
        print(k, round(v, 3))
