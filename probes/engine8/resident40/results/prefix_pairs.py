"""保留无改动和预读头部的完整对照。按首轮双种子排序，另留一个探索组合。"""
import argparse
import json
from pathlib import Path

from tiering import ranking, read_batches
from verify import require

CONTROLS = {600, 813, 1030, 1503, 1612, 1642, 1686, 1688, 1767, 1810}
MANDATORY = CONTROLS | {1817, 1818, 1854, 1855, 1857, 1860}
PAIRS = {"both": (1832, 1834), "head_pv": (1858, 1863), "qk_pv": (1859, 1862)}
FULL = MANDATORY.union(*PAIRS.values(), {1856, 1861})


def choose(data, first):
    require(set(data) == {77, 79} and all(set(x) == FULL for x in data.values()), "首筛清单不符")
    require(all(v[2] == 24 for s in data.values() for b in s.values() for v in b.values()),
            "首筛轮换不完整")
    order = ranking(data, base=1810)
    eligible = {right: label for label, (_, right) in PAIRS.items()}
    best = next(eligible[v] for v in order if v in eligible)
    remain = sorted(set(PAIRS) - {best})
    explore = remain[(first // 2 + sum(data)) % len(remain)]
    builds = sorted(MANDATORY.union(PAIRS[best], PAIRS[explore]))
    require(len(builds) == 20, "补测清单大小")
    return dict(best=best, explore=explore, builds=builds, next_seeds=[78, 80])


def replay(batches, first, follow):
    data = {}
    for i, seed in enumerate((77, 79)):
        require(set(batches[first+i]) == {seed}, "首筛种子")
        data.update(batches[first+i])
    plan = choose(data, first)
    if follow is not None:
        require(follow > first+1, "补测与首筛重叠")
        for i, seed in enumerate(plan["next_seeds"]):
            row = batches[follow+i]
            require(set(row) == {seed} and sorted(row[seed]) == plan["builds"], "补测名单")
            require(all(v[2] == 20 for b in row[seed].values() for v in b.values()), "补测轮换")
    return plan


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("first", type=int)
    p.add_argument("--follow", type=int)
    args = p.parse_args()
    print(json.dumps(replay(read_batches(Path(__file__).resolve().parent), args.first, args.follow)))
