"""核对同一份程序里三种调度开关的缓冲区范围与发布依赖。"""
from graphlib import TopologicalSorter
from itertools import product

from verify import require


def offsets(width=640, skip_blocks=200):
    require(width == 640, "物理列数")
    # 以半精度元素为单位，步幅参数以 32 字节为单位。
    actual = [(2*r+part, r + part*(width+16*skip_blocks)//width)
              for r in range(6) for part in range(2)]
    require(16*skip_blocks == 5*width and
            actual == [(2*i+j, 6*j+i) for i in range(6) for j in range(2)], "两段写入偏移")
    return actual


def graph(arm, terminal=False, wait_sender=True, finish=True):
    require(0 <= arm < 8, "开关组合")
    early = bool(arm & 2)
    late = bool(arm & 4) and not terminal
    g = TopologicalSorter()
    for rank, token in product(range(8), range(6)):
        p = rank, token
        g.add(("ready", p), ("last_store", rank))
        g.add(("header", p), ("prepare", p) if early else ("ready", p))
        # 生产者即使在准备阶段先写了通知内容，也仍需等矩阵核写回。
        require(wait_sender, "发件核缺少 W2 完成依赖")
        g.add(("read", p), ("ready", p), ("prepare", p))
        g.add(("reduce", p), ("read", p))
        for dest in range(8):
            g.add(("data", p, dest), ("reduce", p))
            g.add(("drain", p), ("data", p, dest))
            g.add(("notify", p, dest), ("drain", p), ("header", p))
    for dest, token, lane in product(range(8), range(6), range(3)):
        block = dest, token, lane
        start, stop = ((0, 1728), (1728, 3456), (3392, 5120))[lane]
        g.add(("recv", block), ("prep_post", block))
        ready = ("last_store", dest)
        if not late:
            g.add(("recv", block), ready)
        for rank in range(start//640, (stop-1)//640+1):
            g.add(("copy", block, rank), ("recv", block), ("notify", (rank, token), dest))
            g.add(("full", block), ("copy", block, rank))
        if late:
            require(finish, "接收完成后仍需等待本路矩阵核")
            g.add(("full", block), ready)
        g.add(("consume", block), ("full", block))
    return tuple(g.static_order())


def effects(folder):
    from flat_pairs import frames, paired
    data = frames(folder, 2494)
    for bit in (1, 2, 4):
        for state in range(8):
            if state & bit:
                continue
            a = 2486+state
            yield (bit, a, a+bit, *paired(data, a, a+bit))
