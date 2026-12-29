"""Independent CPU integer references for the two T5 down projections."""
from collections import Counter

import numpy as np

E, ROWS, K, N = 16, 15, 2304, 5120
# Separate consecutive full, empty and singleton cases. End with full repeats then empty.
COUNTS = (0, 15, *range(1, 15), 15, 0)
SENTINEL = -777


def same(got, expected, context):
    if got.shape != expected.shape or got.dtype != expected.dtype:
        raise ValueError((context, got.shape, expected.shape, got.dtype, expected.dtype))
    if not np.array_equal(got, expected):
        bad = got != expected
        pos = np.unravel_index(bad.argmax(), got.shape)
        raise ValueError((context, int(bad.sum()), tuple(map(int, pos)),
                          int(got[pos]), int(expected[pos])))


def signed_pairs(values):
    """Decode the low then high two's-complement nibble, including -8."""
    v = values.view(np.uint8)
    two = np.empty((*v.shape, 2), dtype=np.int8)
    two[..., 0] = (v & 15).astype(np.int8)
    two[..., 1] = (v >> 4).astype(np.int8)
    return (two ^ 8) - 8


def nz_matrix(raw):
    # [80,2304,32] physical NZ bytes, adjacent nibbles along N.
    pairs = raw.transpose(0, 2, 1).reshape(N // 2, K)
    return signed_pairs(pairs).transpose(0, 2, 1).reshape(N, K)


def packed_matrix(packed):
    # [20,36,256,32] with adjacent nibbles along K.
    cols = packed.transpose(0, 2, 1, 3).reshape(N, K // 2)
    return signed_pairs(cols).reshape(N, K)


def route(case, layer):
    """Construct grouped local assignments for five tokens with three routes each."""
    count = COUNTS[case]
    # A cyclic allocation of distinct tokens in each group enforces the per-token cap.
    order = [(layer * 3 + 7 * i) % E for i in range(E)]
    if case == 1:
        groups = {e: 1 for e in order[1:]}
    elif case == 2:
        groups = {order[0]: 1}
    else:
        width = 5 if case == len(COUNTS)-2 else 1 + (case + layer) % 5
        groups = {order[(case + i // width) % E]: min(width, count-i)
                  for i in range(0, count, width)}
    expert_rows = [e for e, size in sorted(groups.items()) for _ in range(size)]
    tags = [(e << 8) | groups[e] for e in expert_rows]
    return groups, np.array(tags + [-1] * (16-len(tags)), dtype=np.int32)


def routed_ref(x, nz, scales, groups):
    """Compare the two signed activation planes separately, before MSD merging."""
    result = np.full((32, N), SENTINEL, dtype=np.float16)
    rows = signed_pairs(x.reshape(2 * ROWS, K // 2)).reshape(2 * ROWS, K)
    start = 0
    for e, size in sorted(groups.items()):
        stop = start + 2 * size
        product = rows[start:stop].astype(np.int32) @ nz_matrix(nz[e]).astype(np.int32).T
        result[start:stop] = product.astype(np.float32) * scales[e]
        start = stop
    return result.view(np.int16)


def self_test(layers):
    # Enumerate all pairs of bytes for adjacent K positions and two N channels.
    pair = np.arange(K // 2 * (N // 2), dtype=np.uint32).reshape(K // 2, N // 2)
    a, b = pair.astype(np.uint8), (pair >> 8).astype(np.uint8)
    raw = np.stack((a, b), axis=1).reshape(K, 80, 32).transpose(1, 0, 2).copy()
    cols = np.empty((K // 2, N), dtype=np.uint8)
    cols[:, ::2] = (a & 15) | (b << 4)
    cols[:, 1::2] = (a >> 4) | (b & 240)
    packed = cols.T.reshape(20, 256, 36, 32).transpose(0, 2, 1, 3).copy()
    same(packed_matrix(packed), nz_matrix(raw), 'two-byte permutation')
    lut = np.arange(256)
    expect = np.stack([((v + 8) % 16) - 8 for v in (lut, lut >> 4)], axis=1).astype(np.int8)
    same(signed_pairs(lut.astype(np.uint8)), expect, 'signed byte')
    for layer in range(layers):
        covered = set()
        for case, count in enumerate(COUNTS):
            groups, tags = route(case, layer)
            ids = (tags[:count] >> 8).tolist()
            if (Counter(ids) != groups or (tags[count:] != -1).any()
                    or not all(0 <= e < E and 1 <= size <= 5 for e, size in groups.items())
                    or not all((tags[i] & 255) == groups[e] for i, e in enumerate(ids))
                    or any(len(set(ids[i::5])) != len(ids[i::5]) for i in range(5))):
                raise ValueError(('bad route', layer, case))
            covered.update(ids)
        if covered != set(range(E)):
            raise ValueError(('uncovered experts', layer, covered))
