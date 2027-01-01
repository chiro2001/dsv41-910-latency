"""双缓冲收件的最后写入者。按逻辑对端单独追踪每一代是否发布。"""


# 索引是收发路号异或后的值，元素是该轮每条消息覆盖的连续原始叶数。
# 零表示本次不写。独立于设备的位反转、分片与通知顺序。
LANES = {
    (8,): (0, 1, 1, 1, 1, 1, 1, 1),
    (4, 2): (0, 1, 1, 1, 4, 0, 0, 0),
    (2, 4): (0, 1, 2, 0, 2, 0, 2, 0),
    (2, 2, 2): (0, 1, 2, 0, 4, 0, 0, 0),
}


class Mailbox:
    def __init__(self, rank, calls):
        if rank not in range(8) or calls < 0:
            raise ValueError((rank, calls))
        self.rank = rank
        self.calls = calls
        self.writes = {}

    def advance(self, shapes, completed):
        writes = self.writes.copy()
        step = self.calls
        for shape in shapes:
            step += 1
            for delta, width in enumerate(LANES[shape]):
                if width:
                    peer = self.rank ^ delta
                    writes[peer] = (step, peer - peer % width, width)
        if step != completed or step <= self.calls or len(writes) != 7:
            raise ValueError((step, completed, self.calls, writes))
        self.calls, self.writes = step, writes

    def last(self, peer, age):
        if age not in (0, 1):
            raise ValueError(age)
        step, first, width = self.writes[peer]
        return step * 40 - age, first, width
