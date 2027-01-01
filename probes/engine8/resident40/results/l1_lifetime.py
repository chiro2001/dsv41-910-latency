"""检查 W1 在 L1 中复用 A 和最后一片 B 的条件，只建模 MTE1、MTE2 的读写先后。"""
from itertools import accumulate
from verify import require

PLANS = ("1111", "112", "121", "211", "22", "13")
A = 16 * 5120 // 2
STRIDE = 192 * 1280 // 2
L1 = 512 * 1024
SCALE = 8192


def lifetimes(plan, widths, *, handoff=True, retire=True, stride=STRIDE):
    """用前驱位图验证任意曝光顺序下的读写冲突。两个搬运引擎各自保持指令序。"""
    lengths = tuple(map(int, plan))
    require(len(lengths) >= 2 and min(lengths) >= 1 and sum(lengths) == 4, "分组")
    require(4*stride+2*SCALE <= L1 and A <= stride, "L1 容量")
    groups = list(zip(accumulate(lengths, initial=0), lengths))
    # MTE2 writes to L1, MTE1 reads from it. An edge is a completed flag or pipe order.
    last = {"read": 0, "write": 0}
    accesses = []

    def access(kind, lo, size, wait=0):
        hi = lo + size
        require(0 <= lo < hi <= 4*stride, "越界或覆盖 scale")
        before = last[kind] | wait
        for idx, (op, x, y) in enumerate(accesses):
            if op != kind and lo < y and x < hi:
                require(before & (1 << idx), "读写没有先后保证")
        last[kind] = before | (1 << len(accesses))
        accesses.append((kind, lo, hi))
        return last[kind]

    released = [0]*4
    for task, width in enumerate(widths):
        require(width in (64, 128, 192) and width*1280//2 <= stride, "列宽")
        if task == 0:
            addr = 3*stride
            a = access("write", addr, A)
            a_read = access("read", addr, A, a)
        ready = []
        for first, count in groups:
            wait = released[first] if retire else 0
            if first+count == 4 and task == 0 and handoff:
                wait |= a_read
            if width == 192:
                done = access("write", first*stride, count*STRIDE, wait)
            else:
                for slot in range(first, first+count):
                    done = access("write", slot*stride, width*1280//2, wait)
            ready.append(done)
        for (first, count), done in zip(groups, ready, strict=True):
            for slot in range(first, first+count):
                released[first] = access("read", slot*stride, width*1280//2, done)
    return len(accesses)


def routes():
    # Each core runs at most nine products. The final partial wave may use fewer columns.
    yield ()
    for full in range(9):
        for last in (64, 128, 192):
            yield (192,)*full + (last,)


if __name__ == "__main__":
    for k in PLANS:
        print(k, sum(lifetimes(k, widths) for widths in routes()))
