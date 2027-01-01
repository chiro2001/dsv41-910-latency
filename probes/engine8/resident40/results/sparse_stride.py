"""对满 512 行的稀疏键逐个核验 32 B 块和两次写回的交集。"""
from verify import require

PADDING = (0, 1, 2, 4, 8, 16)


def config(build):
    require(2665 <= build <= 2676, "稀疏键构建")
    return PADDING[(build-2665) % 6], 32 if build >= 2671 else 64


def transfer(build, extra=0, ahead=False):
    pad, step = config(build)
    shape = 32*(64+pad)
    require(1024+32*shape <= 192*1024, "暂存空间")
    # 行号是在原来的物理页内配对顺序确定后的号。每行 512 个 BF16 元素。
    ub = {}
    dest = set()
    for start in range(0, 64, step):
        for row in range(start, start+step):
            for lane in range(32):
                ptr = lane*(64+pad)+row
                require(ptr < shape and ptr not in ub, "取行覆盖")
                ub[ptr] = row, lane
        limit = start+step-int(ahead)
        for lane in range(32):
            for row in range(start, start+step):
                offset = lane*(64+pad+extra)+row
                require(row < limit and ub.get(offset) == (row, lane), "分段读取未就绪或跨行")
                for core in range(8):
                    target = lane*512+core*64+row
                    require(target not in dest, "两核写入重叠")
                    dest.add(target)
    require(dest == set(range(512*32)), "缺少列块")
    return shape*32, 64//step
