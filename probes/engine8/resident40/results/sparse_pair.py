"""核对成对读索引、复用页表项和跨页或末键的物理地址顺序。"""
from verify import require

LIMIT = 512+(2**31-2)//2


def pair(x, y, pages, physical, stride, ratio, end, packed, reuse):
    require(ratio in (1, 2) and len(pages) == 64 and reuse in (0, 1, 2), "配置")
    size = 128//ratio
    mask = 2**32-1
    x, y = x & mask, y & mask
    if packed:
        bits = int.from_bytes(x.to_bytes(4, 'little')+y.to_bytes(4, 'little'), 'little')
        x, y = bits & mask, bits >> 32
    i, j = (v if v < size*64 else 0 for v in (x, y))
    shared = (False, i//size == j//size, i ^ j < size)[reuse]
    p = pages[i//size]
    q = p if shared else pages[j//size]

    def offset(page, row):
        return (page if 0 <= page < physical else 0)*stride + (row % size)*512

    a, b = offset(p, i), offset(q, j)
    if a > b and a-b <= LIMIT and x < end-1 and y < end-1 and end > 0:
        return b, a
    return a, b
