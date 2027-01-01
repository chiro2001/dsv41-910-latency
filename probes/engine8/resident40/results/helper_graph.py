"""枚举 W1 四份列分的静态分工，估算逐层最忙一路的权重片数和波数。"""
from itertools import combinations, permutations

RANKS = tuple(range(8))
PAIRS = tuple(combinations(range(4), 2))
ARCS = tuple(permutations(range(4), 2))
BASE = (15,) * 4 + (240,) * 4
BYTES = 5120 * 1152 // 2


def partition(mask):
    if not 0 < mask < 256 or mask.bit_count() != 4:
        raise ValueError(mask)
    return tuple(mask if mask & (1 << rank) else mask ^ 255 for rank in RANKS)


def mapping(pattern, directed):
    """每行代表一个执行者，掩码中的每一位代表一个权重所属路。"""
    edges = ARCS if directed else PAIRS
    if pattern not in range(1 << len(edges)):
        raise ValueError(pattern)
    result = [1 << r for r in RANKS]
    for i, (a, b) in enumerate(edges):
        high = (pattern >> i & 1) * 4
        for side in (0, 4):
            r, s = a + side, b + (side ^ high)
            result[r] |= 1 << s
            if not directed:
                result[s] |= 1 << r
    return tuple(result)


def choices():
    fixed = tuple(partition(k) for k in range(1, 256, 2) if k.bit_count() == 4)
    split = tuple(mapping(k, False) for k in range(64))
    directed = tuple(mapping(k, True) for k in range(4096))
    return dict(residue=tuple(m for m in fixed if m in split),
                partition=fixed, symmetric=split, directed=directed)


def loads(plan, counts):
    if len(counts) != 8 or min(counts) < 0 or not 6 <= sum(counts) <= 36:
        raise ValueError(counts)
    return tuple(sum(x for j, x in enumerate(counts) if mask >> j & 1) for mask in plan)


def price(plan, counts):
    peak = max(loads(plan, counts))
    return peak, (peak + 3) // 4
