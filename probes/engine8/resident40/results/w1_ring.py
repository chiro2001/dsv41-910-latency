"""W1 完整波之间三槽轮换，检查预取占用和尾波边界。"""
from verify import require


def simulate(build, waves, tail, *, bad_slot=False, leak=False):
    if 2733 <= build <= 2744:
        build = 2525
    prime = 2617 <= build <= 2628
    require((2514 <= build <= 2525 or prime) and 0 <= waves <= 9 and tail in (0, 64, 128, 192),
            "越界的构建、波数或列数")
    arm = 5 if prime else (build - 2514) % 6
    both = prime and (build - 2617) % 6 >= 3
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
        if both:
            put(0, 1, 1, 192)
    for t in range(waves + bool(tail)):
        main = t < waves
        width = 192 if main else tail
        i, j, k = ((t % 3, (t+1) % 3, (t+2) % 3) if ring else (t % 2, 1-t % 2, 2))
        if not (pre and main and (early or t > 0)):
            put(t, 0, i, width)
        if not (pre and main and ring and (t > 0 or both)):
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


def activation(build, products, *, omit_drain=False):
    """返回按发出顺序排列的事件。固定 12 行，所有专家复用一份激活。"""
    require(2617 <= build <= 2628 and 0 <= products <= 10, "首波构建和任务数")
    policy = (build - 2617) % 3
    events = []
    free, ready, hot = True, False, False
    for index in range(-1, products):
        if index == 0:
            events.append("product")
        if index == (-1 if policy else 0):
            require(free and not ready, "激活覆盖")
            free, ready = False, True
            events.append("copy")
        if index == (-1 if policy == 2 else 0):
            require(ready and not hot, "激活未到")
            ready, hot = False, True
            events.append("load")
        if index == -1 and not ready and not free:
            free = True
            events.append("release")
        if index == -1:
            events.append("mask")
        else:
            require(hot, "缺少驻留激活")
            events.append("use")
        if not free and not ready:
            free = True
            events.append("release")
    if not products and policy == 1 and not omit_drain:
        require(ready and not free, "空核无待收事件")
        ready, free = False, True
        events.append("drain")
    require(free and not ready, "激活事件未配平")
    return events


def chunks(build, width):
    """按实际面板顺序给出 (K 起点、K 片长、L0B 字节偏移、传输次数)。"""
    require(2733 <= build <= 2744 and width in (64, 128, 192), "列宽或编号")
    arm = (build-2733) % 6
    k = {192: 320 if arm >= 3 else 256, 128: 320 if arm % 3 == 2 else 256,
         64: 640 if arm % 3 else 256}[width]
    require(k % 64 == 0 and 1280 % k == 0 and k*width//2 <= 32768, "权重分块")
    for i in range(0, 5120, k):
        slot = i//k % 2
        require((i+k)*16//2 <= 65536 and (i % 1280 + k)*width//2 <= 131072, "输入越界")
        yield i, k, slot*32768, k*width//1024


if __name__ == "__main__":
    for build in (*range(2514, 2526), *range(2617, 2629), *range(2733, 2745)):
        print(build, sum(simulate(build, waves, tail)
                         for waves in range(10) for tail in (0, 64, 128, 192)))
