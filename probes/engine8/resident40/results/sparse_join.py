"""稀疏层在取行后如何唤醒六个 QK 核。只检查先后关系，不拟合性能。"""
from graphlib import TopologicalSorter

from verify import require


def replay(build, *, missing=None, late=False):
    require(2530 <= build <= 2541, "未知的构建编号")
    mode = (build-2530) % 3
    warm = (build-2530) % 6 >= 3
    g = TopologicalSorter()
    ancestors = {}

    def issue(op, *parents):
        require(op not in ancestors, "重复发射")
        g.add(op, *parents)
        ancestors[op] = parents

    issue("score")
    for v in range(48):
        issue(("partial", v), "score")
    issue("tiles", *(("partial", v) for v in range(48)))
    for v in range(12):
        issue(("merge", v), "tiles")
    issue("positions", *(("merge", v) for v in range(12)))
    for v in range(48):
        issue(("store", v), "positions")
    for c in range(6):
        issue(("window", c), "score")
    wait = [("store", v) for v in range(48) if v != missing]
    if mode == 0:
        wait.extend(("window", c) for c in range(6))
    issue("gathered", *wait)
    for c in range(6):
        pair = [("lane", i) for i in (2*c, 2*c+1)]
        for op in pair:
            issue(op, "gathered")
        start = ("window", c)
        if mode == 1:
            issue(("event11", c), *pair)
            start = ("event11", c)
        issue(("event10", c), *pair)
        if mode == 2 and not late:
            start = ("event10", c)
        if mode == 0:
            start = "gathered"
        issue(("count", c), start)
        issue(("keys", c), ("count", c))
        if warm:
            issue(("local_qk", c), ("window", c))
        else:
            issue(("local_qk", c), ("window", c), ("event10", c), ("count", c))
        issue(("result", c), ("event10", c), ("keys", c), ("local_qk", c))
    for c in range(6, 22):
        issue(("preload", c), "score" if mode else "gathered")
    issue("project", *(("result", c) for c in range(6)),
          *(("preload", c) for c in range(6, 22)))
    # Reconstruct the closure from the edges, independently of the node order.
    for op in g.static_order():
        require(op in ancestors, "未声明的节点")
        reached = set(ancestors[op])
        for parent in list(reached):
            reached.update(ancestors[parent])
        ancestors[op] = reached
    for c in range(6):
        require(all(("store", v) in ancestors[("count", c)] for v in range(48)),
                "矩阵核在取行完成前读长度")
        require(("result", c) in ancestors["project"], "未等待 QK 结果")
        require(("window", c) in ancestors[("result", c)], "未等待窗口")
    return mode, warm, ancestors
