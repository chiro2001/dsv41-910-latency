"""以原始发件核序号映射到 6 个有效任务。"""
from verify import require

STARTS = (0, 6, 12, 18, 21, 24)


def slots(start, swap=False):
    require(0 <= start <= 24 and (not swap or start >= 6), "映射越界或置换重叠")
    result = {}
    for core in range(48):
        if core < 36 and core % 2 == 0:
            continue
        j = core // 2 if core < 36 else core - 18
        if swap:
            n = j + start if j < 6 else j - start if start <= j < start+6 else j
        else:
            n = (j - start) % 2**32
        if n < 6:
            require(n not in result, "重复发送")
            result[n] = core
    require(set(result) == set(range(6)), "发送核不齐")
    return tuple(result[n] for n in range(6))


if __name__ == "__main__":
    for start in STARTS:
        print(start, *slots(start))


def send_map(build, rank):
    """把每个 token 的目的路集合分给换位后的物理核。"""
    from post_fan import senders
    require(2889 <= build <= 2900, "分工编号")
    offset = (build-2889) % 6
    start, count = ((24, 6), (18, 6), (18, 12))[offset % 3]
    physical = tuple(range(1, 36, 2)) + tuple(range(36, 48))
    seen = {}
    for t in range(6):
        for j, chunks, peers in senders(2633 + offset // 3, rank, t):
            index = j + start if j < count else j
            core = physical[index]
            require(chunks == tuple(range(5)) and core not in seen, "分片或发件核重叠")
            seen[core] = t, peers
    return seen
