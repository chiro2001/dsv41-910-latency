"""W13 四路列分片的物理坐标与预填充恢复开销。只用整数下标，不加载权重。"""
import csv
import math
from pathlib import Path
from statistics import mean
from helper_budget import FULL_COPY, LAYERS, LOCAL, SHARD_BYTES

RANKS = 8
GROUP = 4
PLANE = 4096
SLABS = 80
PACKETS = 18
WORDS_PER_RANK = GROUP * LOCAL * SHARD_BYTES * 2  # 每个下标选择一个 INT4 元素


def check(rank, position):
    if (type(rank) is not int or type(position) is not int
            or not 0 <= rank < RANKS or not 0 <= position < WORDS_PER_RANK):
        raise ValueError('W13 物理坐标越界')


def inside(offset):
    """交换两个 3 位字坐标，再交换另一个 3 位坐标和字内半字节编号。"""
    a, b = divmod(offset, 512)
    b, c = divmod(b, 64)
    c, d = divmod(c, 8)
    return ((c * 8 + d) * 8 + a) * 8 + b


def pack(owner, position):
    check(owner, position)
    plane, lane = divmod(position, PLANE)
    plane, slab = divmod(plane, SLABS)
    half, column = divmod(plane, 9)
    half, side = divmod(half, GROUP)
    expert, half = divmod(half, 2)
    dest = owner // GROUP * GROUP + side
    gap = owner ^ dest
    tile, inner = divmod(half * 9 + column, 3)
    plane = (((gap * LOCAL + expert) * 6 + tile) * SLABS + slab) * 3 + inner
    return dest, plane * PLANE + inside(lane)


def restore(dest, position):
    check(dest, position)
    plane, lane = divmod(position, PLANE)
    plane, inner = divmod(plane, 3)
    plane, slab = divmod(plane, SLABS)
    slot, tile = divmod(plane, 6)
    gap, expert = divmod(slot, LOCAL)
    half, column = divmod(tile * 3 + inner, 9)
    plane = ((expert * 2 + half) * GROUP + dest % GROUP) * 9 + column
    return dest ^ gap, (plane * SLABS + slab) * PLANE + inside(lane)


def recovery_ms():
    with Path(__file__).with_suffix('.csv').open(newline='') as f:
        rows = list(csv.DictReader(f))
    if [int(r['iteration']) for r in rows] != list(range(1, 13)):
        raise ValueError('期望 12 个连续的还原轮次')
    times = [float(r['rank_max_ms']) for r in rows]
    if not all(math.isfinite(x) and x > 0 for x in times):
        raise ValueError('还原耗时必须是正的有限数值')
    return times


def budget():
    if PACKETS * SLABS * PLANE != 2 * SHARD_BYTES:
        raise ValueError('分片大小和物理排列不匹配')
    block = LOCAL * SHARD_BYTES
    scratch = 2 * GROUP * block
    template = (GROUP - 1) * block
    times = recovery_ms()
    return dict(saved_copy_bytes=FULL_COPY, template_bytes=template, buffer_bytes=scratch,
                net_bytes=FULL_COPY - template - scratch, peer_bytes_per_layer=template,
                mean_ms=mean(times), max_ms=max(times), serial_chunk_ms=LAYERS * mean(times))


if __name__ == '__main__':
    for key, value in budget().items():
        print(key, value)
