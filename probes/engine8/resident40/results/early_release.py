"""W1 已完成的前缀，及它对同一矩阵核后续 W2 等待的影响。"""
import csv
from itertools import product
from math import isfinite
from pathlib import Path
from statistics import mean

from compare import select


def early(ids, k):
    """每四路独立排序，返回可以提前处理的位置。重复专家保守地按行计数。"""
    if k not in (4, 8, 12, 16) or len(ids) != 36 or any(x not in range(384) for x in ids):
        raise ValueError((ids, k))
    low = sum(e < 192 for e in ids)
    slots = []
    for index, pos in enumerate(sorted(range(36), key=lambda j: (ids[j], j))):
        if index - (low if ids[pos] >= 192 else 0) < k:
            slots.append(pos)
    return slots


def queue_gain(windows, poll=0.1, slack=False):
    """每项是原等待时间、该专家的命中数和整行可提前的时间，单位为微秒。"""
    if not isfinite(poll) or poll < 0:
        raise ValueError(poll)
    gain = 0.0
    for wait, hits, advance in windows:
        if hits not in range(1, 7) or not all(isfinite(x) and x >= 0 for x in (wait, advance)):
            raise ValueError((wait, hits, advance))
        extra = max(wait - poll * hits, 0)
        if slack and extra < 0.25:
            continue
        gain = min(gain + extra, advance)
    return gain


def compare_replay(folder):
    frames = select(folder, range(2244, 2248))
    out = {}
    with (folder / "grant-replay-2247.csv").open(newline="") as stream:
        for r in csv.DictReader(stream):
            k, seed, length = (int(r[f]) for f in ("prefix", "seed", "length"))
            key = (k, seed, length)
            eligible, moved, tight, slack, poll = (float(r[f]) for f in
                ("eligible", "earlier", "tight_us", "slack_us", "poll_us"))
            if (key in out or int(r["probe"]) != 1658 or not 0 <= moved <= eligible <= 37*2*k
                    or not all(isfinite(t) and t >= 0 for t in (slack, tight)) or poll != 0.1):
                raise ValueError(r)
            pairs = [row[2239][0] - row[2239+k//4][0]
                     for (_, s, _, l), row in frames.items() if (s, l) == (seed, length)]
            if len(pairs) != 2:
                raise ValueError(key)
            out[key] = tight, slack, mean(pairs)
    if set(out) != set(product((4, 8, 12, 16), (77, 79), (128, 2048))):
        raise ValueError("缺少回放条件")
    return out


if __name__ == "__main__":
    for key, row in sorted(compare_replay(Path(__file__).resolve().parent).items()):
        print(*key, *(round(x, 2) for x in row))
