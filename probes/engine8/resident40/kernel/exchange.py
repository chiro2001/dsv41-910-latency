"""用实际分片边界复核八路 POST 输入和联合词表头的拼接。"""

import numpy as np


def _check(array, shape, kinds):
    if not isinstance(array, np.ndarray) or array.shape != shape or array.dtype.kind not in kinds:
        raise ValueError(f"数组须符合 {shape} 及类型 {kinds}")


def gather_post(shards, markers, generation):
    """单个接收端。每个 128 列分片的标记依次表示代次、来源和片号。"""
    _check(shards, (8, 6, 640), "u")
    _check(markers, (8, 30, 3), "iu")
    if shards.dtype != np.uint16:
        raise ValueError("分片必须为 BF16 位型")
    result = np.empty((6, 5120), dtype=np.uint16)
    for token in range(6):
        for begin, length in ((0, 1728), (1728, 1664), (3392, 1728)):
            # 中间核多读的 64 列也必须已就绪，但只由最后一个核写出。
            local = np.empty(1728, dtype=np.uint16)
            end = begin + local.size
            for peer in range(begin // 640, (end - 1) // 640 + 1):
                base = peer * 640
                left, right = max(begin, base) - base, min(end, base + 640) - base
                for part in range(left // 128, (right - 1) // 128 + 1):
                    index = token * 5 + part
                    if tuple(markers[peer, index]) != (generation, peer, index):
                        raise ValueError(f"分片标记不符，来源 {peer}，片号 {index}")
                local[base + left - begin:base + right - begin] = shards[peer, token, left:right]
            result[token, begin:begin + length] = local[:length]
    return result


def waves():
    """产生 (物理 Vector 核, 波次, 行切片, 列切片)，按连续块分给 24 个 Cube。"""
    tiles, remainder = divmod(253, 24)
    for cube in range(24):
        first = cube * tiles + min(cube, remainder)
        count = tiles + (cube < remainder)
        for wave in range(3):
            left = first + wave * 4
            right = min(left + 4, first + count)
            columns = slice(left * 64, min(right * 64, 16160))
            for side in range(2):
                yield 2 * cube + side, wave, slice(3 * side, 3 * side + 3), columns


def panels(column):
    """一个本地词表块依次读取的 20 个 K256 面板号。"""
    if not 0 <= column < 16160 or column % 64:
        raise ValueError("本地词表块必须从 64 的整数倍开始")
    group = column // 768 if column < 15360 else 0
    odd = group % 2
    start = group // 2 - odd
    return [(start + (1 - 2 * odd) * n) % 20 for n in range(20)]


def peers(rank, vector):
    """各轮的 (发往, 收自)，本地片直接拷贝。"""
    if not 0 <= rank < 8 or not 0 <= vector < 48:
        raise ValueError("路号或核号越界")
    for step in range(7):
        distance = 1 + (vector + step) % 7
        yield (rank + distance) % 8, (rank - distance) % 8


def gather_vocab(rank, logits, stamps, generation):
    """以 [来源, 核, 波次] 表示解码后的远端就绪标记，返回一个接收端的完整词表。"""
    if type(rank) is not int or not 0 <= rank < 8:
        raise ValueError("接收路号越界")
    _check(logits, (8, 6, 16160), "u")
    _check(stamps, (8, 48, 3), "iu")
    if logits.dtype != np.uint16:
        raise ValueError("词表必须为 BF16 位型")
    out = np.empty((6, 8, 16160), dtype=np.uint16)
    for vector, wave, rows, cols in waves():
        out[rows, rank, cols] = logits[rank, rows, cols]
        for _, src in peers(rank, vector):
            if stamps[src, vector, wave] != generation:
                raise ValueError(f"词表标记不符，来源 {src}，核 {vector}，波次 {wave}")
            out[rows, src, cols] = logits[src, rows, cols]
    return out.reshape(6, 129280)
