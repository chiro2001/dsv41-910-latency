"""W1 解码表与预填充原始表的可逆置换。以物理分片为单位。"""
from itertools import product

QUARTER_BYTES = 576 * 5120 // 2
SELECTED = 48 * 2 * QUARTER_BYTES
HELPERS = 3 * SELECTED
OWNER = 4 * SELECTED


def check_side(side):
    if type(side) is not int or side not in range(4):
        raise ValueError("无效路号")


def layout(side):
    """各输出槽使用的源分片号，前 384 个放入解码表，其余留给预填充。"""
    check_side(side)
    native = [row * 4 + (side ^ gap) for gap, row in product(range(4), range(96))]
    return native[:96] + list(range(384, 672)) + native[96:]


def inverse(side):
    """从原权重的逻辑分片号直接构造恢复索引。"""
    check_side(side)
    result = []
    for src in range(384):
        row, lane = divmod(src, 4)
        gap = side ^ lane
        result.append(row if gap == 0 else 384 + (gap - 1) * 96 + row)
    result.extend(range(96, 384))
    return result


def transpose(data, reverse=False):
    """转置每个 INT4 小块，并把每三个 64 列面按 K 分块交错。"""
    import numpy as np
    if data.shape != (QUARTER_BYTES,) or data.dtype != np.uint8 or type(reverse) is not bool:
        raise ValueError("物理分片")
    x = data.reshape((3, 80, 3, 64, 32) if reverse else (3, 3, 80, 64, 32))
    values = np.stack((x & 15, x >> 4), axis=-1).reshape(*x.shape[:-1], 64)
    tiles = values.transpose(0, 2, 1, 4, 3)
    return (tiles[..., ::2] | (tiles[..., 1::2] << 4)).reshape(-1)
