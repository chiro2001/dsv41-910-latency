"""W1 的归属路利用原列接回任务。只建模工作量，不改动专家路由。"""
from helper_graph import RANKS, loads, mapping


def lower_bound(plan, counts):
    """允许逐份任意接回时的最小峰值。每个任务只能交给原执行者或权重所属路。"""
    loads(plan, counts)
    if any(((plan[i] >> j) ^ (plan[j] >> i)) & 1 for i in RANKS for j in RANKS):
        raise ValueError("需要双向配对")
    peak = 0
    for mask in range(1, 256):
        demand = sum((plan[r] & mask).bit_count() * counts[r]
                     for r in RANKS if mask >> r & 1)
        size = mask.bit_count()
        peak = max(peak, (demand + size - 1) // size)
    return peak


def pairs(plan, stage):
    for r in range(4):
        # 取每对中低两位较小的一方。它可以位于任一高位分组。
        if (r ^ stage) < r:
            continue
        for i in (r, r + 4):
            j, = [s for s in RANKS if plan[i] >> s & 1 and (i ^ s) % 4 == stage]
            yield i, j


def balance(counts, pattern=63, order=(1, 2, 3), estimates=None, prefix=0):
    """每轮只有四对不相交的路。接回按专家号排序的末尾，保留固定先算的前缀。"""
    if not set(order) <= {1, 2, 3} or len(order) != len(set(order)):
        raise ValueError(order)
    if not 0 <= prefix <= 36:
        raise ValueError(prefix)
    plan = mapping(pattern, False)
    estimated = counts if estimates is None else estimates
    if any(a > b for a, b in zip(counts, estimated, strict=True)):
        raise ValueError(estimated)
    actual = list(loads(plan, counts))
    work = list(loads(plan, estimated))
    freedom = {}
    for helper, mask in enumerate(plan):
        reserved = prefix
        for owner in sorted(RANKS, key=lambda i: (i ^ helper) % 4):
            if mask >> owner & 1:
                pinned = min(counts[owner], reserved)
                freedom[owner, helper] = counts[owner] - pinned
                reserved -= pinned
    moved = {}
    for stage in order:
        for a, b in pairs(plan, stage):
            i, j = (a, b) if work[a] < work[b] else (b, a)
            proposal = min(estimated[i], (work[j] - work[i]) // 2)
            count = min(proposal, freedom[i, j])
            moved[i, j] = count
            work[i] += proposal
            work[j] -= proposal
            actual[i] += count
            actual[j] -= count
    return tuple(actual), moved
