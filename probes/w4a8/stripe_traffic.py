"""Compare W2 weight *payloads* for TP8 replay. No model or latency simulation.

The input is [..., 40, 36] routed IDs. Count each expert once per layer.
Assume that every 64-channel stripe of a live expert is read exactly once
from a cold store. Ignore scales, metadata, transaction alignment, activations,
per-token traffic and communication. A 320-wide physical pitch can still be
needed with variable-width reads. All byte counts are for W4 and N=5120.
"""
from pathlib import Path

import numpy as np

BYTES_PER_CHANNEL = 5120 // 2
RANKS = 8
ODD_RANK_WIDTHS = np.array([256, 320, 320, 256] * 2, dtype=np.int64)


def widths():
    """Return logical widths in rank order for even and odd expert IDs."""
    result = np.stack((576 - ODD_RANK_WIDTHS, ODD_RANK_WIDTHS))
    assert np.all(result.sum(axis=1) == 2304)
    assert np.all(result.sum(axis=0) == 576)
    assert np.all((result == 320) | (result == 256))
    return result


def traffic(ids):
    """Compare the average rank and the sum of per-layer maximum rank bytes."""
    ids = np.asarray(ids)
    if (ids.ndim != 3 or ids.shape[1:] != (40, 36) or ids.shape[0] < 1
            or not np.issubdtype(ids.dtype, np.integer)
            or ids.min() < 0 or ids.max() >= 384):
        raise ValueError('expected nonempty integer [steps, 40, 36] target IDs in [0,384)')
    s = np.sort(ids, axis=-1)
    first = np.ones_like(s, dtype=bool)
    first[:, :, 1:] = s[:, :, 1:] != s[:, :, :-1]
    live = first.sum(axis=-1)
    odd = (first & ((s & 1) == 1)).sum(axis=-1)
    counts = np.stack([live - odd, odd], axis=-1)
    logical = (counts @ widths()) * BYTES_PER_CHANNEL
    uniform = live * (320 * BYTES_PER_CHANNEL)
    assert np.array_equal(logical.sum(axis=-1), live * 2304 * BYTES_PER_CHANNEL)
    assert np.all(logical <= uniform[:, :, None])
    assert np.array_equal(logical.max(axis=-1), (288 * live + 32 * abs(live - 2 * odd)) * BYTES_PER_CHANNEL)
    return uniform.sum(axis=1), logical.sum(axis=1).mean(axis=-1), logical.max(axis=-1).sum(axis=1)


def describe(ids):
    padded, average, slowest = (float(row.mean()) for row in traffic(ids))
    return dict(mean_step_MB=round(padded / 1e6, 3),
                striped_mean_step_MB=round(average / 1e6, 3),
                striped_layer_max_MB=round(slowest / 1e6, 3),
                mean_reduction_pct=round((1 - average / padded) * 100, 3),
                layer_max_reduction_pct=round((1 - slowest / padded) * 100, 3))


def main():
    only_even = np.zeros((1, 40, 36), dtype=np.int32)
    balanced = only_even.copy()
    balanced[..., 1] = 1
    a, b, c = traffic(only_even)
    assert a.item() == c.item() == 40 * 320 * BYTES_PER_CHANNEL
    assert b.item() == 40 * 288 * BYTES_PER_CHANNEL
    a, b, c = traffic(balanced)
    assert a.item() == 40 * 640 * BYTES_PER_CHANNEL
    assert b.item() == c.item() == 40 * 576 * BYTES_PER_CHANNEL
    with np.load(Path(__file__).with_name('routes.npz'), allow_pickle=False) as data:
        for n in (128, 2048):
            print(n, describe(data['target' + str(n)]))


if __name__ == '__main__':
    main()
