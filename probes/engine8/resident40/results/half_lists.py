"""复算两组专家分开排表后，每一轮 24 核的 W2 分配。"""
from verify import require


def ledger(low, high, policy):
    require(0 <= low and 0 <= high and 6 <= low+high <= 36, "专家数组合")
    require(policy in range(6), "次序")
    first = int(0 < high < low) ^ int(policy >= 4)
    k = (0, 6, 8, 12, 8, 12)[policy]
    sizes = (low, high)
    front, back = sizes[first], sizes[1-first]
    a, b = min(front, k), min(back, k)
    for core in range(24):
        for p in range(core//2, front+back, 12):
            q = p
            if a <= p < front+b:
                q += front-a if p < a+b else -b
            which = first ^ int(q >= front)
            slot = q-front if q >= front else q
            require(0 <= slot < sizes[which], "读取了无效槽")
            yield p//12, core, which, slot, (core%2)*320


def check():
    total = 0
    for n in range(6, 37):
        for low in range(n+1):
            high = n-low
            for policy, k in enumerate((0, 6, 8, 12, 8, 12)):
                left = [(0, x) for x in range(low)]
                right = [(1, x) for x in range(high)]
                if bool(0 < high < low) != (policy >= 4):
                    left, right = right, left
                order = left[:k] + right[:k] + left[k:] + right[k:]
                actual = sorted(ledger(low, high, policy))
                expected = [(i//12, 2*(i%12)+j, side, pos, 320*j)
                            for i, (side, pos) in enumerate(order) for j in (0, 1)]
                require(actual == expected, "分配和预先排列的列表不符")
                total += 1
    return total


if __name__ == "__main__":
    print(check())
