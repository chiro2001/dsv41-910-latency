"""Estimate block demand for the measured four-source hybrid KV layout."""
import csv
import sys
from memory import GIB, snapshots

BLOCK = 128
# Three ratio-two slots are widened to hold a sliding-window page.
# A ratio-one slot holds both the BF16 KV and its INT8 index with scale.
POOL_BLOCK_BYTES = 3 * BLOCK * 1024 + BLOCK * (1024 + 128 + 2)


def blocks(limit, chunk=2048):
    """Per-session accounting for async TP8, 40 target and three draft layers."""
    if limit < 1 or chunk < 1:
        raise ValueError('non-positive limit or prefill chunk')
    full = (limit + BLOCK - 1) // BLOCK
    # The scheduler may have two batches in flight. Allow a partial first block.
    window = min(127 + 2 * chunk, limit)
    per_group = (window + BLOCK - 1) // BLOCK + 1
    # One circular-state group and 10 target SWA groups plus the draft group.
    return full + 1 + 11 * per_group


def verify_history():
    runs = snapshots()
    for n, records in runs.items():
        for r in records:
            count, rest = divmod(int(r['unified_pool_bytes']), POOL_BLOCK_BYTES)
            if rest or 8192 * count // blocks(8192) != int(r['reported_tokens']):
                raise ValueError(f'unexpected historical allocation in R{n}')
    return len(runs)


def plan():
    yield ('input_tokens', 'sessions', 'context_limit', 'prefill_chunk',
           'blocks_per_session', 'pool_gib')
    for tokens in (131072, 524288):
        for count in (1, 2, 4, 8):
            for chunk in (2048, 1024, 512):
                limit = tokens + 1152
                per_session = blocks(limit, chunk)
                yield (tokens, count, limit, chunk, per_session,
                       f'{count * per_session * POOL_BLOCK_BYTES / GIB:.5f}')


if __name__ == '__main__':
    verify_history()
    csv.writer(sys.stdout, lineterminator='\n').writerows(plan())
