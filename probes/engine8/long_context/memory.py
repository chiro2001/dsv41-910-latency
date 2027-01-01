"""Reproduce historical snapshots and a per-DIE payload model for independent requests."""
import csv
from pathlib import Path
import sys

GIB = 1 << 30
RUNS = (79, 106, 109, 110, 119, 120, 303, 566, 1074, 1692, 1880, 2441, 2616, 2887, 2888)
ROOT = Path(__file__).resolve().parent


def snapshots():
    with (ROOT / 'warmup.csv').open(newline='') as f:
        rows = list(csv.DictReader(f))
    if [(int(r['run']), int(r['rank'])) for r in rows] != [(n, d) for n in RUNS for d in range(8)]:
        raise ValueError('incomplete rank coverage')
    for row in rows:
        if not 0 < float(row['allocated_gib']) <= float(row['reserved_gib']):
            raise ValueError('unexpected allocator snapshot')
    return {n: rows[8*i:8*i+8] for i, n in enumerate(RUNS)}


def payload(length, concurrency, *, output=256, lookahead=6, partitions=1):
    """Model only retained states. Each sequence has private SWA and compression state."""
    if (length <= 0 or concurrency <= 0 or output < 0 or lookahead < 0
            or partitions not in (1, 2, 4, 8)):
        raise ValueError('invalid request dimensions')
    def ceildiv(a, b):
        return (a + b - 1) // b
    total = length + output + lookahead
    if total > 2**20:
        raise ValueError('context overflow')
    # Three ratio-two producers and one ratio-one producer. For sharding,
    # charge the heaviest rank as if all partial pages land on that rank.
    data = 0
    for ratio in (2, 2, 2, 1):
        page = 128 // ratio
        pages = ceildiv(ceildiv(total, ratio), page)
        data += ceildiv(pages, partitions) * page * (512 * 2 + 128 + 2)
    # One full window plus lookahead, rounded to whole pages. No prefix sharing.
    swa = 43 * ceildiv(min(128, length + output) + lookahead, 128) * 128 * 512 * 2
    ring = 3 * 32 * 2 * 512 * 4
    return concurrency * (data + swa + ring)


def matrix():
    yield ('input_tokens', 'sessions', 'output_tokens', 'lookahead', 'replicated_gib',
           'two_way_gib', 'four_way_gib', 'eight_way_gib')
    for length in (131072, 524288):
        for sessions in (1, 2, 4, 8):
            yield (length, sessions, 256, 6,
                   *(f'{payload(length, sessions, partitions=p) / GIB:.4f}' for p in (1, 2, 4, 8)))


def compare(left, right):
    if len(left) != 8 or len(right) != 8:
        raise ValueError('eight DIEs required')
    # Match devices, without substituting one maximum for the eight ratios.
    def index(rows):
        result = {int(row['die']): row for row in rows}
        if set(result) != set(range(8)):
            raise ValueError('duplicate or missing DIE')
        return result
    a, b = index(left), index(right)
    rates = []
    for i in range(8):
        x, y = int(a[i]['process_bytes']), int(b[i]['process_bytes'])
        if x <= 0 or y <= 0 or min(int(r[i]['free_mib']) for r in (a, b)) < 0:
            raise ValueError('invalid memory reading')
        rates.append(y / x - 1)
    return max(rates), min(int(b[i]['free_mib']) for i in range(8))


def report():
    ref = snapshots()
    for key in ('reserved_gib', 'allocated_gib', 'graph_gib', 'unified_pool_bytes', 'reported_tokens'):
        x, y = (max(float(r[key]) for r in ref[n]) for n in (303, 2888))
        print(f'{key} {x:g} -> {y:g} ({(y/x - 1):+.2%})')


if __name__ == '__main__':
    if sys.argv[1:] == ['--matrix']:
        csv.writer(sys.stdout, lineterminator='\n').writerows(matrix())
    elif len(sys.argv) == 1:
        report()
    else:
        raise SystemExit('use --matrix or no arguments')
