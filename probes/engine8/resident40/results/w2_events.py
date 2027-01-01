"""W2 的 M→MTE1 事件所有权。只接受每个编号只有一个负责方的协议。"""
from verify import require


def owners(pipe, whole):
    assigned = {}

    def claim(source, ids):
        for slot in ids:
            require(slot not in assigned, f"事件 {slot} 有多个负责方")
            assigned[slot] = source

    if pipe:
        claim("TPipe", (0, 1, 2))
    claim("逐片", (0, 1))
    if whole:
        claim("整块", (2, 3))
    return assigned


def check(tasks, whole=True):
    require(type(tasks) is int and 0 <= tasks <= 4, "任务数")
    free = dict.fromkeys(owners(False, whole), True)
    reads = 0

    def take(slot):
        require(free[slot], "未释放便覆盖")
        free[slot] = False

    def give(slot):
        require(not free[slot], "重复发布")
        free[slot] = True

    for t in range(tasks):
        if whole:
            take(2+t%2)
        for step in range(12):
            take(step%2)
            reads += 1
            give(step%2)
        if whole:
            give(2+t%2)
    for slot in free:
        take(slot)
    return reads
