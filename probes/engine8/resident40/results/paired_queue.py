"""由首轮公开分组重建补测名单，核验同进程和两次冷启动的快测覆盖。"""
import argparse
import json
from pathlib import Path

from queue_cost import batch, fit, predict
from tiering import plan, read_batches
from verify import require


def replay(folder, first, second, cold=None):
    require(second == first + 1, "需要相邻的首轮和补测")
    data = read_batches(folder)
    chosen = plan(data[first], first, [79], base=1642, k=5, explore=1,
                  protect=[1503, 1612, 1686, 1688, 1767],
                  explore_pool=[1759, 1760, 1761, 1762, 1763, 1765, 1766])
    require(chosen["seed"] == 77 and set(data[second]) == {79}, "种子不匹配")
    require(sorted(data[second][79]) == chosen["builds"], "实际名单与首轮选择不同")
    pair = batch(folder, second)
    require(len(pair) == 2, "需要两批")
    widths = [len(data[first][77]), len(chosen["builds"])]
    for i, row in enumerate(pair):
        require(row["verify"] == "fast" and row["builds"] == widths[i], "覆盖不匹配")
    model = fit(folder)
    wall = pair[0]["queue_wall_s"]
    result = dict(selected=chosen, widths=widths, calls=sum(r["calls"] for r in pair),
                  predicted_joint_s=predict(model, widths)["queue_wall_s"],
                  predicted_split_s=sum(predict(model, [n])["queue_wall_s"] for n in widths),
                  joint_s=wall, time_to_first_rank_in_worker_s=pair[0]["worker_cumulative_s"],
                  time_to_both_ranks_in_worker_s=pair[1]["worker_cumulative_s"])
    if cold is not None:
        require(len(set([first, second, *cold])) == 4, "必须是四个不同批次")
        separate = [batch(folder, n, single=True)[0] for n in cold]
        for a, b in zip(pair, separate, strict=True):
            for field in ("builds", "calls", "seeds", "verify"):
                require(a[field] == b[field], "测量工作量不匹配")
            require(shape(data[a["run"]]) == shape(data[b["run"]]), "种子、构建或采样数不同")
        total = sum(r["queue_wall_s"] for r in separate)
        result.update(split_s=total, saved_s=total-wall, saved_percent=100*(1-wall/total))
    return result


def shape(group):
    return {(s, build, case): stats[2] for s, seed in group.items()
            for build, cases in seed.items() for case, stats in cases.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--joint", nargs=2, type=int, default=[1789, 1790])
    parser.add_argument("--split", nargs=2, type=int)
    args = parser.parse_args()
    result = replay(args.folder, *args.joint, args.split)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
