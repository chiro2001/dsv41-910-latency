"""Storage-only upper bounds for four-way W1 helper copies on eight devices."""
import csv
import sys
from geometry import BASE, PAIR
from memory import GIB

HIDDEN = 5120
FFN = 2304
LOCAL = 384 // 8
LAYERS = 40
EXPERT_BYTES = HIDDEN * 2 * FFN // 2
SHARD_BYTES = EXPERT_BYTES // 4
FULL_COPY = SHARD_BYTES * LOCAL * LAYERS * 3


def reserve(layout, available_blocks, length, batch, *, chunk=2048, extra_blocks=0):
    """Hold the observed pool budget constant. Charge one null block and optional slack."""
    if batch not in (1, 2, 4, 8) or length not in (131072, 524288):
        raise ValueError('unexpected service cell')
    if available_blocks <= 0 or extra_blocks < 0:
        raise ValueError('invalid block count')
    demand = batch * layout.demand(length + 1152, chunk) + 1 + extra_blocks
    difference = (available_blocks - demand) * layout.pages
    if difference < 0:
        return difference, None
    # One helper holds a quarter for each of three peers. Use the same
    # integer expert count on every peer, across all target layers.
    return difference, min(LOCAL * LAYERS, difference // (3 * SHARD_BYTES))


def table():
    yield ('run', 'input', 'sessions', 'pool_blocks', 'budget_delta_gib',
           'balanced_expert_limit', 'fraction_pct')
    for run, layout, pool in ((3066, BASE, 31755), (3067, PAIR, 40274)):
        for length in (131072, 524288):
            for batch in (1, 2, 4, 8):
                delta, count = reserve(layout, pool, length, batch)
                coverage = None if count is None else f'{count * 100 / (LOCAL * LAYERS):.2f}'
                yield (run, length, batch, pool, f'{delta / GIB:.5f}', count, coverage)


if __name__ == '__main__':
    csv.writer(sys.stdout, lineterminator='\n').writerows(table())
