"""检查两次向量会合之间的生产者、读者和 POST 分工。"""
from verify import require

SEND = tuple(range(42, 48))
RECV = tuple(range(0, 36, 2))


def schedule(rx, tx, *, missing=None, advance=()):
    require(rx in (0, 1) and tx in (0, 1, 2), "收发配置")
    # 数值为最早可见阶段。0 表示门控后，1 和 2 分别表示两次向量会合后。
    writes = {("index", i): (i, 1) for i in range(36)}
    writes.update({("scale", i): (i, 2) for i in range(36)})
    writes.update({("shared", i): (i+36, 2) for i in range(8)})
    reads = []
    for t, v in enumerate(SEND):
        for i in range(t*6, t*6+6):
            reads.append((v, "index", i, 1 if tx else 2))
            reads.append((v, "route", i, 1 if tx else 2))
            reads.append((v, "score", i, 1 if tx else 2))
            reads.append((v, "bias", i, 1 if tx == 2 else 2))
        for i in range(36):
            reads.append((v, "scale", i, 2))
        for i in range(8):
            reads.append((v, "shared", i, 2))
    for b, v in enumerate(RECV):
        for name in ("residual", "coefficients"):
            reads.append((v, name, b, 1 if rx else 2))
    require(set(SEND).isdisjoint(RECV), "收发角色冲突")
    for v, key, i, step in reads:
        if key in advance:
            step -= 1
        source, ready = writes.get((key, i), (None, 0))
        require(ready <= step and (source is None or source != missing), "读取未发布的输入")
    return reads
