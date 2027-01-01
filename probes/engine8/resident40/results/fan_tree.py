"""八路交换的逻辑依赖、规约顺序和链路预算。仅使用标准库。"""
from dataclasses import dataclass
from math import isfinite
from itertools import product

SHAPES = ((8,), (4, 2), (2, 4), (2, 2, 2))
RANKS = range(8)


@dataclass(frozen=True)
class Step:
    group: int
    stride: int

    def lane(self, rank):
        return (rank // self.stride) % self.group

    def slot(self, rank):
        # 组内按位倒序，保证前后半区相加时恰好配对。
        v = self.lane(rank)
        return int(format(v, f'0{self.group.bit_length()-1}b')[::-1], 2)

    def peers(self, rank, shard, reverse):
        peers = tuple(rank ^ ((1 + (shard + j) % (self.group - 1)) * self.stride)
                      for j in range(self.group - 1))
        return peers[::-1] if reverse else peers


def stages(shape):
    if shape not in SHAPES:
        raise ValueError(shape)
    stride = 1
    for group in shape:
        yield Step(group, stride)
        stride *= group


def tree(shape, shard, reverse):
    # 叶为源路编号，二元组表示按左右顺序转 FP32 相加再舍入到 BF16。
    values = dict(zip(RANKS, RANKS, strict=True))
    sent = {r: set() for r in RANKS}
    for step in stages(shape):
        out = {}
        for rank in RANKS:
            payload = step.peers(rank, shard, False)
            marker = step.peers(rank, shard, reverse)
            if (rank in payload or set(payload) != set(marker)
                    or set(payload) & sent[rank] or len(set(payload)) != step.group - 1):
                raise ValueError("对端冲突")
            sent[rank].update(payload)
            slots = [None] * step.group
            for source in (rank, *marker):
                slot = step.slot(source)
                if slots[slot] is not None:
                    raise ValueError("槽号冲突")
                if source != rank and rank not in step.peers(source, shard, reverse):
                    raise ValueError("没有对端发布")
                slots[slot] = values[source]
            while len(slots) > 1:
                n = len(slots) // 2
                slots = list(zip(slots[:n], slots[n:], strict=True))
            out[rank] = slots[0]
        values = out
    return values


def generations(sequence):
    # 一位掩码代表一个发送者。交换各级后，本轮末端必须依赖八路全部入口。
    # 因此再次使用同一奇偶缓冲时，所有对端均已进入过中间一轮。
    seen = {}
    for gen, shape in enumerate(sequence):
        active = {r: 1 << r for r in RANKS}
        for step in stages(shape):
            outgoing = {}
            for r in RANKS:
                for peer in step.peers(r, gen % 30, False):
                    key = r, peer, gen % 2
                    if seen.get(key, -2) > gen - 2:
                        raise ValueError("同一代复写")
                    seen[key] = gen
                    outgoing[r, peer] = active[r]
            next_state = active.copy()
            for r in RANKS:
                for peer in step.peers(r, gen % 30, gen % 2):
                    next_state[r] |= outgoing[peer, r]
            active = next_state
        if set(active.values()) != {255}:
            raise ValueError("缺少跨代依赖")
    return len(seen)


def validate():
    expected = (((0, 1), (2, 3)), ((4, 5), (6, 7)))
    for shape, shard, reverse in product(SHAPES, range(30), (False, True)):
        if set(tree(shape, shard, reverse).values()) != {expected}:
            raise ValueError((shape, shard, reverse))
    for sequence in product(SHAPES, repeat=4):
        generations(sequence)


def budget(shape, gb_s=100.0):
    if not isfinite(gb_s) or gb_s <= 0:
        raise ValueError(gb_s)
    sends = sum(step.group - 1 for step in stages(shape))
    per_message = 1024 * 2 + 32
    layer = 30 * sends * per_message
    saved = 30 * (7 - sends) * per_message / (gb_s * 1000)
    return (sends, 40 * layer, round(saved * 40, 6),
            round(saved / (len(shape) - 1), 6) if len(shape) > 1 else 0.0)


if __name__ == "__main__":
    validate()
    for option in SHAPES:
        print(option, *budget(option))
