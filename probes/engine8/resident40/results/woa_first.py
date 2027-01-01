"""检查 WoA 的 L0B 双缓冲、MTE2 到 MTE1 的交接、释放后覆盖及 K 序。"""
from verify import require


def simulate(core, pre, packed, *, skip=False, no_release=False):
    require(0 <= core < 22 and pre in (0, 1, 2) and packed in (True, False), "投影配置")
    width = 48 if core < 20 else 32
    gid = core if core < 20 else 0
    base = gid//2 - (gid & 1)
    direction = 1 - 2*(gid & 1)
    require(128*1024 + width*4096*2 <= 512*1024 and 2*width*256*2 <= 65536, "容量")
    queue = set(range(4))
    slots, order = {}, []

    def occupy(j):
        slot = j % 2
        require(j//4 not in queue and slot not in slots, "未到达或覆盖仍在使用的槽")
        slots[slot] = j

    if pre:
        queue.remove(0)
        for j in range(pre):
            if not skip:
                occupy(j)
    for chunk in range(4):
        if chunk or not pre:
            queue.remove(chunk)
        for k in range(4*chunk, 4*chunk+4):
            if k >= pre:
                occupy(k)
            require(slots.get(k % 2) == k, "错误权重片")
            order.append((k, (base + direction*k) % 16))
            if k or not no_release:
                del slots[k % 2]
        # 已转入 L0B 的 48 列分块，此后允许覆盖为 WoB 的权重。
        if width == 48:
            require(40960*(chunk+1) <= width*1024*(chunk+1), "下游覆盖过早")
    require(not queue and not slots, "未退休")
    return tuple(order), 1 if packed else 4, pre*width*256*2
