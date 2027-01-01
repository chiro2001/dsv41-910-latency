"""W1 完整波之间三槽轮换，检查预取占用和尾波边界。"""
from verify import require


def simulate(build, waves, tail, *, bad_slot=False, leak=False):
    require(2514 <= build <= 2525 and 0 <= waves <= 9 and tail in (0, 64, 128, 192),
            "越界的构建、波数或列数")
    arm = (build - 2514) % 6
    ring = arm >= 3
    pre = arm % 3 != 0
    early = arm % 3 == 2
    active = {}
    reads = 0
    advanced = 0

    def put(t, part, slot, width):
        nonlocal reads
        require(0 <= slot < 3 and slot not in active, "覆盖未消费的槽")
        active[slot] = t, part, width
        reads += width*1280//2

    if early and waves:
        put(0, 0, 0, 192)
    for t in range(waves + bool(tail)):
        main = t < waves
        width = 192 if main else tail
        i, j, k = ((t % 3, (t+1) % 3, (t+2) % 3) if ring else (t % 2, 1-t % 2, 2))
        if not (pre and main and (early or t > 0)):
            put(t, 0, i, width)
        if not (pre and main and ring and t > 0):
            put(t, 1, j, width)
        put(t, 2, k, width)
        for part, slot in enumerate((i, j, k, i)):
            require(active.pop(slot, None) == (t, part, width), "专家、片号或列宽不符")
            if part == 0:
                put(t, 3, i, width)
            if pre and main and (t+1 < waves or leak):
                if part == 1:
                    put(t+1, 0, i if bad_slot else j, 192)
                    advanced += 1
                if part == 2 and ring:
                    put(t+1, 1, k, 192)
                    advanced += 1
        if t+1 >= waves:
            require(not active, "跨入尾波")
    require(reads == (waves*192+tail)*2560, "权重读取量")
    return advanced


if __name__ == "__main__":
    for build in range(2514, 2526):
        print(build, sum(simulate(build, waves, tail)
                         for waves in range(10) for tail in (0, 64, 128, 192)))
