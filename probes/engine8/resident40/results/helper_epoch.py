"""检查 W1 激活分片的代次。每个位置随路由变化，只有参与者收发。"""
from itertools import product


def group(owner, across):
    if owner not in range(8):
        raise ValueError(owner)
    return tuple(owner ^ p for p in ((0, 5, 6, 7) if across else (0, 1, 2, 3)))


def markers(seq, *, across=True, shared=True):
    """输入是当前执行代次和该位置的专家所属路。允许夹杂其他执行路径。"""
    previous = 0
    local = [0] * 8
    for step, owner in seq:
        if not previous < step < 2**31:
            raise ValueError(step)
        previous = step
        current = group(owner, across)
        for lane in current:
            local[lane] = step if shared else local[lane] + 1
        yield tuple(local[lane] for lane in current)


def conflicts(across, shared):
    """对所有连续两次归属组合，列出第二次有任一侧不一致的组合。"""
    result = set()
    for a, b in product(range(8), repeat=2):
        _, second = markers([(1, a), (2, b)], across=across, shared=shared)
        if len(set(second)) > 1:
            result.add((a, b))
    return result


def switches(first, second):
    """统计发生代次分歧的位置数以及收发代次不同的分片数。"""
    bad = parts = 0
    for a, b in zip(first, second, strict=True):
        _, (expected, *sent) = markers([(1, a), (2, b)], shared=False)
        n = sum(v != expected for v in sent)
        bad += int(n > 0)
        parts += n
    return bad, parts


if __name__ == "__main__":
    for cross in (False, True):
        print("跨组" if cross else "原分组", *(len(conflicts(cross, shared)) for shared in (False, True)))
