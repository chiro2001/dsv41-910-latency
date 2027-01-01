"""验证注意力分头的读写区间、每头更新次序和两个向量核的通知。"""
from verify import require

HEADS = 8
H = 512


def intervals(token, actual, part, maximum, half):
    require(0 <= token < 6 and half in (0, 1) and part in (0, 1), "分工")
    require(maximum in (160, 512) and 0 < actual <= maximum, "行数")
    n = (actual+31)//32*32
    row = token*2+part
    start = half*4
    return {
        "sink": (start, 4),
        "score": (row*maximum*HEADS + start*n, 4*n),
        "prob": (row*maximum*HEADS + start*n, 4*n),
        "pv": ((row*HEADS + start)*H, 4*H),
        "out": ((token*HEADS + start)*H, 4*H),
    }


def coverage(token, actual, part, maximum, halves):
    require(sorted(halves) == [0, 1], "头重复")
    rows = [intervals(token, actual, part, maximum, half) for half in halves]
    width = (actual+31) & ~31
    row = token*2+part
    expected = {
        "sink": (0, 8),
        "score": (row*maximum*8, 8*width),
        "prob": (row*maximum*8, 8*width),
        "pv": (row*8*H, 8*H),
        "out": (token*8*H, 8*H),
    }
    for key, (start, size) in expected.items():
        (a, u), (b, v) = sorted(r[key] for r in rows)
        require(a == start and a+u == b and b+v == start+size, "覆盖或重叠")
        if key != "sink":
            element = 2 if key in ("prob", "out") else 4
            require(all(x*element % 32 == 0 for x in (a, b, u, v)), "对齐")


def paired_flow(halves, second=None):
    """返回各对 MTE3 发布必须覆盖的头。第二段接续同一向量核上的统计量。"""
    steps = [halves] + ([] if second is None else [second])
    signals = {}
    current = {}
    for part, lanes in enumerate(steps):
        require(sorted(lanes) == [0, 1], "缺少一半")
        for lane, half in enumerate(lanes):
            heads = tuple(range(half*4, half*4+4))
            if part:
                require(current[lane] == heads, "统计量跨核")
            current[lane] = heads
            signals[part+3, lane] = heads
    for lane, heads in current.items():
        signals[0, lane] = heads
    return signals


def verify():
    count = 0
    for halves in ((0, 1), (1, 0)):
        for token in range(6):
            for maximum, part, limit in ((160, 0, 133), (512, 0, 128), (512, 1, 512)):
                for actual in range(1, limit+1):
                    coverage(token, actual, part, maximum, halves)
                    count += 1
        for second in (None, halves):
            signals = paired_flow(halves, second)
            for event in ((3, 0) if second is None else (3, 4, 0)):
                require(sorted(signals[event, 0]+signals[event, 1]) == list(range(8)), "通知覆盖")
    return count


if __name__ == "__main__":
    print(verify())
