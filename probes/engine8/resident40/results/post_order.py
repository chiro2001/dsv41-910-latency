"""静态 POST 发送、取数遍历和本地完成的顺序。"""
from itertools import product
from verify import require


def parameters(build):
    require(2546 <= build < 2558, "静态 POST 构建")
    key = build-2546
    return key//6, key % 6//2, key % 2


def turn(source, dest, token, reverse):
    j = (dest-source-token) % 8
    return 7-j if reverse else j


def peers(build, dest, token, lane, *, correct_reverse=False):
    reverse, walk, _ = parameters(build)
    begin = (0, 1728, 3392)[lane]
    low, high = begin//640, (begin+1727)//640
    if walk == 0:
        return list(range(low, high+1))
    if walk == 1:
        return list(range(high, low-1, -1))
    origin = (dest-token+int(reverse and correct_reverse)) % 8
    first = origin if low <= origin <= high else (low if reverse else high)
    out = []
    for j in range(high-low+1):
        peer = (first+j if reverse else first-j) % 2**32
        if reverse and peer > high:
            peer -= high-low+1
        if not reverse and (peer < low or peer > high):
            peer = (peer+high-low+1) % 2**32
        out.append(peer)
    return out


def check(build, *, correct_reverse=False):
    from post_overlap import graph
    reverse, walk, moved = parameters(build)
    for terminal in (False, True):
        graph(4*moved, terminal)
    first = 0
    for rank, token, lane in product(range(8), range(6), range(3)):
        order = peers(build, rank, token, lane, correct_reverse=correct_reverse)
        # Mask columns are produced by each of the eight 640-column sources.
        columns = range((0, 1728, 3392)[lane], (1728, 3456, 5120)[lane])
        require(sorted(order) == sorted({col//640 for col in columns}), "接收路集合")
        turns = [turn(i, rank, token, reverse) for i in order]
        if walk == 2 and (not reverse or correct_reverse):
            require(turns == sorted(turns), "接收次序不匹配")
        first += turns[0]
    return first
