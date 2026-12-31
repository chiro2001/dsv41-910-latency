"""按 W1 记录布局核对同一步同一层的八路快照。"""

from dataclasses import dataclass

import numpy as np


SIDE = np.dtype([
    ("q", "i1", (6, 5120)),
    ("s", "<f4", (6,)),
    ("route", "<i4", (136,)),
    ("mid", "i1", (36, 2304)),
    ("scale", "<f4", (36,)),
    ("ids", "<i4", (36,)),
    ("tags", "<i4", (36,)),
])
FRAME = np.dtype([("candidate", SIDE), ("reference", SIDE), ("generation", "<i4", (36,))])


@dataclass(frozen=True)
class Difference:
    rank: int
    field: str
    count: int
    offset: int
    candidate: int
    reference: int


def unpack(words):
    """只接受一个连续的小端 int32 记录，不做隐式换型或截断。"""
    if not (isinstance(words, np.ndarray) and words.dtype == np.dtype("<i4")
            and words.shape == (FRAME.itemsize // 4,) and words.flags.c_contiguous):
        raise ValueError("W1 快照长度、类型或连续性不符")
    return words.view(FRAME)[0]


def _validate_reference(rank, ref):
    route = ref["route"]
    experts = route[:36].reshape(6, 6)
    if np.any((experts < 0) | (experts >= 384)):
        raise ValueError(f"rank {rank} 全局专家号越界")

    if np.any(np.diff(np.sort(experts, axis=1), axis=1) == 0):
        raise ValueError(f"rank {rank} 同一位置的 Top6 专家重复")
    owners, local = np.divmod(experts, 48)
    relative = owners ^ rank
    group_ids = np.where(relative < 4, relative * 48 + local, 255)
    if not np.array_equal(route[48:84], group_ids.ravel()):
        raise ValueError(f"rank {rank} 相对专家号错误")

    masks = route[84:132].view("<u8").reshape(6, 4)
    bits = np.left_shift(np.uint64(1), local.astype(np.uint64))
    for peer in range(4):
        expected = np.bitwise_or.reduce(np.where(relative == peer, bits, 0), axis=1)
        if not np.array_equal(masks[:, peer], expected):
            raise ValueError(f"rank {rank} 组内路由位图错误")
    if not np.array_equal(route[36:48].view("<u8"), masks[:, 0]):
        raise ValueError(f"rank {rank} 本地路由位图错误")

    # 同一专家按 token / top-k 顺序稳定排列。ids 从路由槽映射到本地输出行。
    slots = np.flatnonzero(owners.ravel() == rank)
    local = local.ravel()
    order = slots[np.argsort(local[slots], kind="stable")]
    n = len(order)
    ids = np.full(36, -1)
    ids[order] = np.arange(n)
    if not np.array_equal(ids, ref["ids"]):
        raise ValueError(f"rank {rank} 本地行号错误")
    if not (np.array_equal(ref["tags"][:n] >> 8, local[order]) and np.all(ref["tags"][n:] < 0)):
        raise ValueError(f"rank {rank} 本地专家标签错误")
    if any(ref[name][n:].view("u1").any() for name in ("mid", "scale")):
        raise ValueError(f"rank {rank} 参考无效行未清零")


def differences(frames):
    """frames[rank] 为 (header, words)。结构异常抛错，逐字段返回不同字节数及首错。"""
    if set(frames) != set(range(8)) or any(type(r) is not int for r in frames):
        raise ValueError("要求 rank 0 到 7 各一份快照")
    records = []
    for rank in range(8):
        header, words = frames[rank]
        if not (isinstance(header, np.ndarray) and header.shape == (4,)
                and header.dtype == np.dtype("<i8") and 0 <= header[1] <= header[0]
                and 0 <= header[2] < 40 and header[3] in (512, 0)
                and np.array_equal(header, frames[0][0])):
            raise ValueError(f"rank {rank} 步号、层或长度档不符")
        record = unpack(words)
        records.append(record)
        ref = record["reference"]
        _validate_reference(rank, ref)
        for side in ("candidate", "reference"):
            if record[side]["route"][132:].any():
                raise ValueError(f"rank {rank} 路由填充未清零")
        first = records[0]["reference"]
        for name in ("q", "s"):
            if not np.array_equal(ref[name].view("u1"), first[name].view("u1")):
                raise ValueError(f"rank {rank} 参考输入 {name} 不一致")
        if not np.array_equal(ref["route"][:36], first["route"][:36]):
            raise ValueError(f"rank {rank} 参考路由不一致")
        if not np.array_equal(record["generation"], records[rank // 4 * 4]["generation"]):
            raise ValueError(f"rank {rank} 组内通信代次不一致")

    result = []
    for rank, record in enumerate(records):
        for name in SIDE.names:
            actual = record["candidate"][name].view("u1").ravel()
            expected = record["reference"][name].view("u1").ravel()
            diff = np.flatnonzero(actual != expected)
            if diff.size:
                pos = int(diff[0])
                result.append(Difference(rank, name, int(diff.size), pos, int(actual[pos]), int(expected[pos])))
    return result
