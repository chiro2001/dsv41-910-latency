"""W2 的 A1 和 A2 各自持有输入多久。建模 MTE2、MTE1 与 Cube 的先后。"""
from verify import require

K = 2304
SLICE = 192
BLOCK = 16 * K // 2
CHUNK = 16 * SLICE // 2
BANK = 32 * 1024
STEPS = K // SLICE


def address(a, b, scale, slots):
    require(slots in (1, 2), "缓冲数")
    require(a >= BLOCK and b >= K*320//4 and scale >= 320*8, "槽过小")
    require((a|b|scale) % 32 == 0, "地址对齐")
    limit = a*slots + 2*(b+scale)
    require(limit <= 512*1024, "L1 越界")
    return limit


def dependency(tasks, slots, whole, *, release_a1=True, release_a2=True, stride=BANK):
    """用依赖闭包检查地址复用。各流水线按序，跨流水线只承认显式事件。"""
    require(isinstance(tasks, int) and tasks >= 0 and slots in (1, 2), "任务或槽数")
    require(stride >= (BLOCK if whole else CHUNK) and 2*stride <= 2*BANK, "A2 越界")
    last = [0]*3
    ready = {}
    writes = [0]*slots
    compute = [0, 0]
    accesses = []
    lift = 0

    def op(pipe, level, bank, chunk, store, wait=0):
        key = level, bank, chunk
        before = last[pipe] | wait
        prior = ready.get(key)
        if prior is not None:
            prev, want = prior
            require(prev != store and before & want, "未正确等待或消费")
        else:
            require(store, "未写先读")
        bit = 1 << len(accesses)
        ready[key] = store, bit
        accesses.append((pipe, key))
        last[pipe] = before | bit
        return last[pipe]

    for t in range(tasks):
        b = t % slots
        for j in range(STEPS):
            copied = op(0, 1, b, j, True, writes[b] if release_a1 else 0)
        for j in range(STEPS):
            side = t % 2 if whole else j % 2
            if not whole or j == 0:
                lift += 1
                for k in range(STEPS) if whole else (j,):
                    writes[b] = op(1, 1, b, k, False, copied)
                    load = op(1, 2, side, k if whole else 0, True, compute[side] if release_a2 else 0)
            compute[side] = op(2, 2, side, j if whole else 0, False, load)
    require(all(not x for x, _ in ready.values()), "残留")
    return lift, tasks*BLOCK
