"""在 W1 与注意力交叉试验中按对保留构建，避免只补测新算法而失去对照。"""
import argparse
import json
from pathlib import Path

from tiering import ranking, read_batches
from verify import require
from w1_attention import ARMS

FIXED = {600, 813, 1030, 1503, 1612, 1642, 1686, 1688, 1767, 1810}
LOCKED = ("thin", "ring")


def propose(data, first):
    require(set(data) == {77, 79}, "需要 77、79 两个首轮种子")
    order = ranking(data, base=1686)
    require(FIXED.union(*ARMS.values()) <= order.keys(), "首轮配对缺失")
    by_right = {v: k for k, (_, v) in ARMS.items() if k not in LOCKED}
    options = [by_right[k] for k in order if k in by_right]
    top = options[:2]
    rest = sorted(options[2:])
    extra = rest[(first + sum(data)) % len(rest)]
    chosen = [*LOCKED, *top, extra]
    keep = FIXED.union(*(ARMS[k] for k in chosen))
    require(len(keep) == 20, "补测需要 20 个不同构建")
    return dict(top=top, explore=extra, pairs=chosen, builds=sorted(keep), next_seeds=[78, 80])


def replay(folder, first, follow=None):
    batches = read_batches(folder)
    data = {}
    for i, seed in enumerate((77, 79)):
        require(set(batches[first+i]) == {seed}, "首轮种子错误")
        data.update(batches[first+i])
    selection = propose(data, first)
    if follow is not None:
        for i, seed in enumerate(selection["next_seeds"]):
            row = batches[follow+i]
            require(set(row) == {seed} and sorted(row[seed]) == selection["builds"],
                    "实际补测名单或种子与首轮选择不符")
    return selection


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("first", type=int)
    p.add_argument("--follow", type=int)
    args = p.parse_args()
    print(json.dumps(replay(Path(__file__).parent, args.first, args.follow), indent=2))
