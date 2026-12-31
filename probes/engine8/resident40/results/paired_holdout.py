"""复算四批选配、墙钟和共同候选的留出排序。只使用脱敏分组统计。"""
from itertools import combinations
import json
from pathlib import Path
from statistics import median

from pair_selection import propose
from queue_cost import batch, fit, predict
from tiering import ranking, read_batches
from verify import require

SEEDS = (77, 79, 78, 80)
WIDTHS = (24, 24, 20, 20)


def rounds(data, rows):
    """验证每批构建、轮换和种子。前两批决定后两批的实际名单。"""
    require(len(rows) == 4, "需要两批首筛与两批留出")
    frames = {}
    first = rows[0]["run"]
    for i, (row, seed, width) in enumerate(zip(rows, SEEDS, WIDTHS, strict=True)):
        r = row["run"]
        require(r == first + i and row["verify"] == "fast" and row["builds"] == width,
                "批次或工作量变化")
        require(set(data[r]) == {seed}, "种子错序")
        items = data[r][seed]
        require(len(items) == width and all(x[2] == width for v in items.values()
                                            for x in v.values()), "轮换未闭合")
        frames[seed] = items
    plan = propose({s: frames[s] for s in SEEDS[:2]}, first)
    for s in SEEDS[2:]:
        require(sorted(frames[s]) == plan["builds"], "实际补测名单不符")
    return frames, plan


def concordance(a, b):
    """只比较双方都出现、两次均未打平的组合。得分为四种条件里最小的均值收益。"""
    common = sorted(a.keys() & b.keys())
    agree = disagree = ties = 0
    for x, y in combinations(common, 2):
        sign = (a[x] - a[y]) * (b[x] - b[y])
        if sign > 0:
            agree += 1
        elif sign < 0:
            disagree += 1
        else:
            ties += 1
    require(len(common) >= 2, "共同构建太少")
    diff = [abs(float(a[x] - b[x])) for x in common]
    return dict(builds=len(common), agree=agree, disagree=disagree, tied=ties,
                median_abs_change_us=round(median(diff), 3))


def scores(frames, seeds):
    ranked = ranking({s: frames[s] for s in seeds}, base=1810)
    # 排除固定对照，避免靠远离入围线的旧实现抬高一致率。
    return {k: v["floor"] for k, v in ranked.items() if k >= 1817}


def report(folder, first=1840, second=1844):
    require(first + 3 < second, "对照组与复测组有重叠")
    data = read_batches(folder)
    left, right = batch(folder, first + 1), batch(folder, first + 3)
    whole = batch(folder, second + 3)
    old, plan_a = rounds(data, left + right)
    new, plan_b = rounds(data, whole)
    require(set(old[77]) == set(new[77]), "首筛构建不同")
    cold = left[0]["queue_wall_s"] + right[0]["queue_wall_s"]
    hot = whole[0]["queue_wall_s"]
    predicted = predict(fit(folder), WIDTHS)["queue_wall_s"]
    a, b = scores(old, SEEDS[:2]), scores(old, SEEDS[2:])
    c, d = scores(new, SEEDS[:2]), scores(new, SEEDS[2:])
    return dict(same_builds=plan_a["builds"] == plan_b["builds"],
                original_pairs=plan_a["pairs"], repeated_pairs=plan_b["pairs"],
                split_s=round(cold, 6), combined_s=hot, predicted_s=round(predicted, 6),
                saved_s=round(cold - hot, 6), saved_percent=round(100*(cold - hot)/cold, 2),
                calls=sum(row["calls"] for row in whole),
                repeated_first=concordance(a, c), repeated_holdout=concordance(b, d),
                split_to_holdout=concordance(a, b), combined_to_holdout=concordance(c, d))


if __name__ == "__main__":
    print(json.dumps(report(Path(__file__).resolve().parent), indent=2, allow_nan=False))
