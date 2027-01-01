"""无需展开任务表的两组 W2 遍历。每个专家有两份输出，物理行顺序保持。"""
from collections import Counter
from verify import require

CUTS = (0, 4, 6, 8, 10, 12)


def layout(route):
    counts = Counter(route)
    require(len(route) == 36 and all(0 <= k < 384 and n <= 6 for k, n in counts.items()), "路由")
    a = sorted(k for k in counts if k < 192)
    b = sorted(k for k in counts if k >= 192)
    row = 0
    index = {}
    for e in a+b:
        index[row] = (e, counts[e])
        row += counts[e]
    return a, b, sum(counts[k] for k in a), index


def walk(route, cut):
    require(cut in CUTS, "切换点")
    lo, hi, side, index = layout(route)
    rev = len(lo) > len(hi) and side < 36
    step = side if rev else 0
    peer = 0 if rev else side
    a, b = (hi, lo) if rev else (lo, hi)
    left = 36
    until = cut if 0 < cut < len(a) and b else 64
    following = len(b)
    while left:
        e, n = index[step]
        require(n <= left and step+n <= 36, "行范围")
        yield e
        step = (step+n) % 36
        left -= n
        until -= 1
        if until == 0:
            step, peer = peer, step
            until, following = following, 64


def verify(route):
    a, b, _, _ = layout(route)
    a, b = sorted([a, b], key=lambda group: len(group) or 384)
    for cut in CUTS:
        ref = a[:cut]+b+a[cut:] if cut else a+b
        got = list(walk(route, cut))
        require(ref == got, "跳转次序")
        tasks = [(e, col) for e in got for col in (0, 320)]
        require(len(set(tasks)) == 2*len(set(route)), "半行重叠")
        for i in range(24):
            cursor, actual = i, []
            for expert in got:
                if cursor < 2:
                    actual.append((expert, 320*cursor))
                    cursor += 22
                else:
                    cursor -= 2
            require(actual == tasks[i::24] and len(actual) <= 3, "任务错位")
