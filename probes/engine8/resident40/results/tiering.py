"""从快测 CSV 回放两阶段筛选。正收益表示相对同帧对照节省的微秒。"""
import argparse
import json
from collections import Counter, defaultdict
from decimal import Decimal
from math import ceil
from pathlib import Path
from statistics import mean

from compare import CASES
from verify import check_quick, require, table

FIELDS = "run build length seed predecessor samples mean_us p95_us saved_vs_1030_us"
CONTROLS = frozenset((600, 813, 1030))
HISTORICAL = (853, 1017, 1018, 1031)


def rounds(n):
    """一次完整 Williams 轮换中每个构建的样本数。"""
    require(n >= 2, "至少需要两个构建")
    return n if n % 2 == 0 else 2*n


def read_batches(folder):
    """返回批次 → 种子 → 构建 → 四条件。沿用公开统计的完整性检查。"""
    check_quick(folder)
    batches = {}
    for path in sorted(folder.glob("quick-*.csv")):
        for row in table(folder, path.name, FIELDS, ("steady", "mixed")):
            run, seed, build = (row[k] for k in ("run", "seed", "build"))
            case = row["predecessor"], row["length"]
            require(case in CASES and min(run, build) > 0 and seed >= 0, (run, seed, build, case))
            data = batches.setdefault(run, {}).setdefault(seed, {}).setdefault(build, {})
            require(case not in data, "同条件重复")
            data[case] = Decimal(str(row["mean_us"])), Decimal(str(row["p95_us"])), row["samples"]
    for run, batch in batches.items():
        for seed, data in batch.items():
            size = rounds(len(data))
            for build, cells in data.items():
                require(set(cells) == set(CASES) and all(c[2] % size == 0 for c in cells.values()),
                        ("缺少条件或轮换不完整", run, seed, build))
    return batches


def ranking(batch, base=1030):
    """同帧作差，种子等权。保留零收益对照参与历史排序。"""
    require(batch, "缺少种子")
    builds = set(next(iter(batch.values())))
    require(base in builds and all(set(data) == builds for data in batch.values()), "对照或候选不齐")
    require(all(set(cells) == set(CASES) for data in batch.values() for cells in data.values()),
            "缺少条件")
    scores = {}
    for build in sorted(builds):
        delta = [[(data[base][case][i] - data[build][case][i]) for data in batch.values()]
                 for i in (0, 1) for case in CASES]
        gains = list(map(mean, delta))
        scores[build] = dict(floor=min(gains[:4]), average=mean(gains[:4]),
                             p95=min(gains[4:]), worst=min(map(min, delta[:4])),
                             worst_p95=min(map(min, delta[4:])))
    order = sorted(scores, key=lambda b: (-scores[b]["floor"], -scores[b]["average"], b))
    return {b: scores[b] for b in order}


def promote(first, run, seed, k=5, protect=(), explore=1, audit=False, base=1030, explore_pool=None):
    """只读首轮排名。另保留对照、预注册样本和轮换探索名额。"""
    require(k > 0 and explore >= 0, "晋级数须为正，探索数不可为负")
    fixed = CONTROLS | {base} | set(protect)
    require(fixed <= first.keys(), ("缺少必保构建", sorted(fixed - first.keys())))
    candidates = [b for b in first if b not in fixed]
    top = candidates[:k]
    if explore_pool is not None:
        require(len(set(explore_pool)) == len(explore_pool) and set(explore_pool) <= first.keys(),
                "探索池中有重复或不存在的构建")
        pool = set(explore_pool)
    else:
        pool = set(first)
    rest = sorted(pool.intersection(candidates[k:]))
    if rest:
        start = (run + seed) % len(rest)
        rest = rest[start:] + rest[:start]
    probe = rest[:explore]
    kept = set(fixed).union(top, probe)
    # 优先从未入选者按首轮顺序补齐，已有全部构建时不删项。
    spare = [b for b in candidates if b not in kept]
    if explore_pool is not None and not audit:
        spare.sort(key=lambda b: b not in pool)
    extra = spare if audit else spare[:len(kept) % 2]
    kept.update(extra)
    result = dict(controls=sorted(fixed), top=top, explore=probe, extra=extra,
                  audit=audit, builds=sorted(kept), samples=rounds(len(kept)))
    if explore_pool is not None:
        result["explore_pool"] = sorted(pool)
    return result


def plan(batch, run, remaining, **policy):
    require(len(batch) == 1, "只接受一个首轮种子")
    seed = next(iter(batch))
    require(remaining and len(set(remaining)) == len(remaining)
            and all(s >= 0 and s not in batch for s in remaining), "补测种子不合法或重复")
    first = ranking(batch, policy.get("base", 1030))
    return dict(run=run, base=policy.get("base", 1030), seed=seed, next_seeds=sorted(remaining),
                **promote(first, run, seed, **policy))


def combine(batch, follow, decision, base=1030):
    """核对冻结名单后，仅给每个种子均有完整观测的构建排序。"""
    require(base == decision["base"], "两轮对照不一致")
    require(set(batch) == {decision["seed"]} and set(follow) == set(decision["next_seeds"])
            and not (batch.keys() & follow.keys()), "补测种子不匹配")
    keep = set(decision["builds"])
    first = batch[decision["seed"]]
    require(keep <= first.keys() and CONTROLS | {base} <= keep, "补测名单越界")
    require(all(keep == data.keys() for data in follow.values()), "补测构建不匹配")
    return ranking({decision["seed"]: {b: first[b] for b in keep}, **follow}, base)


def work(data, builds, resized=False):
    """同帧统计的采样区时间代理。新名单保留原轮换周期数。"""
    cycles = rounds(len(data))
    n = rounds(len(builds)) if resized else None
    return sum((t * (samples // cycles * n if resized else samples)
                for b in builds for t, _, samples in data[b].values()), Decimal(0))


def audit_pair(run, batch, reverse=False, base=1030, ks=(1, 3, 5), audit=False):
    require(len(batch) == 2 and ks and min(ks) > 0, "回放需要两颗种子和正晋级数")
    a, b = sorted(batch, reverse=reverse)
    first = ranking({a: batch[a]}, base)
    second = ranking({b: batch[b]}, base)
    combined = ranking(batch, base)
    leader = next(iter(first))
    pools = {f"top{k}": list(first)[:k] for k in ks}
    for name, protect in (("keep3", ()), ("keep7", set(HISTORICAL) & first.keys())):
        pools[name] = promote(first, run, a, protect=protect, audit=audit, base=base)["builds"]
    total = work(batch[a], first) + work(batch[b], second)
    panel = mean(first[v]["floor"] - second[v]["floor"] for v in first)
    result = dict(run=run, first_seed=a, second_seed=b, leader=leader, panel_shift=panel,
                  bias=first[leader]["floor"] - second[leader]["floor"],
                  second_worst=second[leader]["worst"], second_worst_p95=second[leader]["worst_p95"],
                  first_us=work(batch[a], first), full_us=total, work={})
    for key in ("keep3", "keep7"):
        chosen = pools[key]
        rest = set(first) - set(chosen)
        weak = [v for v in chosen if v not in CONTROLS | {base} and second[v]["floor"] <= 0]
        cost = work(batch[b], weak) * rounds(len(chosen)) / rounds(len(first))
        result["work"][key] = dict(kept=len(chosen), dropped=len(rest),
                                   nonpositive=len(weak), nonpositive_second_us=cost,
                                   discarded_first_us=work(batch[a], rest),
                                   omitted_second_us=work(batch[b], rest),
                                   replay_second_us=work(batch[b], chosen, True))
    for name, target in (("joint", combined), ("other", second)):
        winner = next(iter(target))
        ref = target[winner]
        summary = dict(winner=winner, rank=list(first).index(winner)+1, sets={})
        for key, pool in pools.items():
            choice = next(v for v in target if v in pool)
            item = target[choice]
            summary["sets"][key] = dict(choice=choice, miss=int(choice != winner),
                                         regret=ref["floor"]-item["floor"],
                                         p95=item["p95"], worst=item["worst"],
                                         worst_p95=item["worst_p95"])
        result[name] = summary
    return result


def summarize(rows):
    require(rows, "没有双种子批次")
    count = len(rows)
    total = sum(r["full_us"] for r in rows)
    first = sum(r["first_us"] for r in rows)
    bias = [r["bias"] for r in rows]
    shift = mean(r["panel_shift"] for r in rows)
    result = dict(batches=count, full_us=total, first_us=first, mean_bias=mean(bias),
                  panel_shift=shift, excess_bias=mean(bias)-shift,
                  mean_abs_change=mean(map(abs, bias)), positive_bias=sum(x > 0 for x in bias),
                  second_worst=min(r["second_worst"] for r in rows),
                  second_worst_p95=min(r["second_worst_p95"] for r in rows), work={})
    for key in rows[0]["work"]:
        group = [r["work"][key] for r in rows]
        costs = {k: sum(g[k] for g in group) for k in group[0]}
        costs["replayed_us"] = first + costs["replay_second_us"]
        costs["saved_pct"] = 100 * (1 - costs["replayed_us"]/total)
        result["work"][key] = costs
    for name in ("joint", "other"):
        group = [r[name] for r in rows]
        result[name] = target = dict(rank_counts=dict(sorted(Counter(g["rank"] for g in group).items())))
        for key in group[0]["sets"]:
            picks = [g["sets"][key] for g in group]
            losses = sorted(p["regret"] for p in picks)
            target[key] = dict(hits=count-sum(p["miss"] for p in picks),
                               mean_regret=mean(losses), p95_regret=losses[ceil(.95*count)-1],
                               max_regret=max(losses), min_p95=min(p["p95"] for p in picks),
                               worst=min(p["worst"] for p in picks),
                               worst_p95=min(p["worst_p95"] for p in picks),
                               tail_losses=sum(p["worst_p95"] < 0 for p in picks))
    return result


def history(batches, base=1030, audit_every=8, details=False):
    require(audit_every >= 0, "抽查周期不可为负")
    runs = sorted(r for r, data in batches.items() if len(data) == 2)
    out = dict(base=base, skipped={r: len(data) for r, data in sorted(batches.items()) if r not in runs},
               audit_every=audit_every)
    for direction in ("lower_first", "higher_first"):
        results = [audit_pair(r, batches[r], direction == "higher_first", base,
                              audit=bool(audit_every and i % audit_every == 0))
                   for i, r in enumerate(runs, 1)]
        out[direction] = summarize(results)
        if details:
            out[direction]["details"] = results
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--base", type=int, default=1030)
    sub = parser.add_subparsers(dest="action", required=True)
    hist = sub.add_parser("history", help="回放双种子批次")
    hist.add_argument("--details", action="store_true")
    hist.add_argument("--through", type=int, help="包含该批及之前的记录")
    hist.add_argument("--audit-every", type=int, default=8, help="每几批做一次整批补测，0 关闭")
    pro = sub.add_parser("plan", help="从单种子批次生成补测名单")
    pro.add_argument("run", type=int)
    pro.add_argument("--next", type=int, nargs="+", required=True)
    pro.add_argument("--protect", type=int, nargs="*", default=[])
    pro.add_argument("--top", type=int, default=5)
    pro.add_argument("--explore", type=int, default=1)
    pro.add_argument("--audit", action="store_true")
    pro.add_argument("--explore-pool", type=int, nargs="+",
                     help="只在预先指定的新构建中分配探索名额，补齐偶数时也优先从中选择")
    pro.add_argument("--follow", type=int, nargs="+", help="复核补测批次并合并排名")
    args = parser.parse_args()
    batches = read_batches(args.folder)
    if args.action == "history":
        if args.through is not None:
            batches = {r: b for r, b in batches.items() if r <= args.through}
        out = history(batches, args.base, args.audit_every, args.details)
    else:
        require(args.run in batches, "没有首轮批次")
        batch = batches[args.run]
        out = plan(batch, args.run, args.next, base=args.base, k=args.top,
                   protect=args.protect, explore=args.explore, audit=args.audit, explore_pool=args.explore_pool)
        if args.follow:
            follow = {}
            for run in args.follow:
                require(run in batches and run != args.run and not follow.keys() & batches[run].keys(),
                        "补测批次缺失或种子重复")
                follow.update(batches[run])
            out["ranking"] = combine(batch, follow, out, args.base)
            out["review"] = [b for b, s in out["ranking"].items()
                             if s["floor"] > 0 and min(s["worst"], s["worst_p95"]) >= 0]
    print(json.dumps(out, default=lambda x: round(float(x), 6), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
