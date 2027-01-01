"""模拟 WoA 排空后 WoB 两个 L0B 槽、五个 L1 槽和就绪事件的复用。"""
from verify import require


def simulate(pre, merge, ahead, *, ack=True, refill=True, release=True, initial=True):
    require(pre in range(3), "预取片数")
    require(131072 + 5*65536 <= 512*1024 and 16*1024*2 <= 131072, "L1 容量")
    require(2*64*256*2 <= 65536, "L0B 容量")
    # WoA 用四次 80 KiB 搬完五个 64 KiB 的块。只有本核排空后才能跨块读取。
    l1 = dict(enumerate(range(5))) if ahead else {}
    l0, ready, events, order = {}, set(), [], []

    def post(slot):
        require(slot not in ready, "就绪事件重复置位")
        ready.add(slot)
        events.append(slot)

    def load(tile):
        chunk = tile//2
        slot = tile%2
        require(l1.get(chunk%5) == chunk and slot not in l0, "读错 L1 或提前覆盖 L0B")
        l0[slot] = tile

    if ahead:
        for tile in range(pre):
            load(tile)
    require(ack, "读取激活前未等齐 WoA 写回")
    grouped = merge and ahead
    for i in range(5):
        if not ahead:
            l1[i] = i
        if initial and (not grouped or i == 0):
            post(i)
    for i in range(8):
        s = i%5
        if not grouped or i == 0 or i >= 5:
            require(s in ready, "激活或权重尚未就绪")
            ready.remove(s)
        for tile in range(2*i, 2*i+2):
            if not ahead or tile >= pre:
                load(tile)
            require(l0.get(tile%2) == tile, "乘法读取未就绪权重")
            order.append(tile)
            if release or tile:
                del l0[tile%2]
        if i < 3:
            l1[s] = i+5
            if refill:
                post(s)
    require(not ready and not l0, "遗漏事件或槽位")
    return tuple(order), tuple(events)
