"""核对 W2 系数和激活在两对缓冲中的发布、消费和异常回收。"""
from verify import require


def schedule(build):
    require(2498 <= build <= 2509, "构建编号")
    return (build - 2498) % 3, (build - 2498) % 6 >= 3


def simulate(build, tasks, failure=None, *, drain=True, stride=3072, signal=True):
    policy, early = schedule(build)
    require(0 <= tasks <= 3 and (failure is None or 0 <= failure < tasks), "任务或故障位置")
    require(320*8 <= stride and stride % 32 == 0 and 396*1024+2*stride <= 512*1024, "系数越界")
    pending = {}
    issued = []
    order = []

    def post(name, t, dest):
        key = name, t % 2
        require(key not in pending, "事件未消费")
        pending[key] = dest

    def wait(name, t, dest):
        require(pending.pop((name, t % 2), None) == dest, "等待的槽位或代次不符")

    def scale(t):
        wait("free", t, t)
        issued.append(t)
        order.append(("scale", t))
        post("scale", t, t)

    for i in range(2):
        post("free", i, i)
    done = 0
    for t in range(tasks):
        if policy == 1 or (policy == 2 and t == 0):
            scale(t)
        if failure == t:
            if policy and drain:
                wait("scale", t, t)
                post("free", t, t+2)
            break
        order.append(("activation", t))
        if early and signal:
            post("ready", t, t)
            order.append(("ready", t))
        if policy == 0:
            scale(t)
        if not early and signal:
            post("ready", t, t)
            order.append(("ready", t))
        wait("ready", t, t)
        if policy == 2 and t+1 < tasks:
            scale(t+1)
        wait("scale", t, t)
        order.append(("fix", t))
        post("free", t, t+2)
        done += 1
    require(done == (tasks if failure is None else failure), "完成数")
    count = done + int(failure is not None and policy != 0)
    require(issued == list(range(count)), "系数丢失或重复")
    for t in range(count, count+2):
        wait("free", t, t)
    require(not pending, "事件未排空")
    return order
