"""WoB 收件，按各来源发标记的轮次读取。"""
from verify import require


def schedule(rank, tile, ahead, group, width):
    require(0 <= rank < 8 and 0 <= tile < 30 and width in (2, 4, 7), "收件配置")
    order = tile % 7
    peers = [(rank + 7 - (order + 6 - j) % 7) % 8 for j in range(7)]
    for start in range(0, 7, width):
        block = peers[start:start + width]
        if ahead:
            for src in block:
                yield "invalidate", src
        for src in block:
            yield "confirm", src
            if not group:
                yield "fence", None
                yield "load", src
        if group:
            yield "fence", None
            for src in block:
                yield "load", src


def check(rank, tile, steps, stale=0):
    """预先失效后若仍读到旧代，该来源仍须执行原轮询。"""
    flushed, confirmed, covered = set(), set(), set()
    loaded = []
    retries = 0
    for op, src in steps:
        if op == "invalidate":
            flushed.add(src)
        elif op == "confirm":
            require(src not in confirmed, "重复确认")
            if src in flushed and (1 << src) & stale:
                retries += 1
            confirmed.add(src)
        elif op == "fence":
            covered.update(confirmed)
        elif op == "load":
            require(src in covered, "载荷缺少已确认代次或屏障")
            j = len(loaded)
            require((src + 1 + (tile + 6 - j) % 7) % 8 == rank, "来源与通知轮次不配")
            loaded.append(src)
        else:
            raise ValueError(op)
    require(len(loaded) == 7 and set(loaded) == set(range(8)) - {rank}, "缺失来源")
    return retries
