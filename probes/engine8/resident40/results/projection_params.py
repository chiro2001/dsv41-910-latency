"""检查提前读取的常量与注意力投影、混合系数的片上存活区间。"""
from verify import require


def stage(build, group, *, gain=110592):
    require(2749 <= build <= 2760 and group in ("query", "kv"), "构建和读取方")
    scope, cast = (build-2749) % 3, (build-2749) % 6 >= 3
    if group == "kv" and not scope:
        return 0
    k = 1280 if group == "query" else 512
    # 常量与 finish 的临时空间并存。原位置 4096 只能在 finish 结束后复用。
    taken = [(0, 9344), (61440, 101760)]
    copies = 0

    def reserve(offset, size):
        require(offset % 32 == 0 and offset+size <= 192*1024, "片上对齐与容量")
        require(all(offset >= end or offset+size <= start for start, end in taken), "与在途操作冲突")
        taken.append((offset, offset+size))

    for p in (106496, gain):
        reserve(p, k*2)
        copies += k*2
    if cast:
        for p in (16384, 24576):
            reserve(p, k*4)
    if group == "kv" and scope == 2:
        for p in (34816, 35072, 35328, 35584):
            reserve(p, 256)
            copies += 256
    return copies
