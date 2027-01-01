"""在统一表父本下复核多组策略和改变代码位置后的对照。"""
from pathlib import Path
from statistics import mean

from breadth import FIELDS
from crossover import BUILDS, SEEDS, validate_frame
from verify import table, require


LONG_2525 = (2629, 2645, 2661, 2677, 2693, 2709)
SHORT_2525 = (2729, 2745, 2761, 2788, 2814, 2830, 2846, 2872, 2901, 2929)
SHORT_2717 = (2945, 2961, 2977, 2993, 3009, 3026, 3042)
STARTS = (2347, 2363, 2383, 2399, 2409, 2454, 2464, 2482, 2494, 2510, 2526, 2542, 2558, 2584) + LONG_2525 + SHORT_2525 + SHORT_2717


def first(start):
    require(start in STARTS, "快测起点")
    return start - (8 if start == 2494 else 6 if start in (2409, 2464, 2482) else 12)


def parent(start):
    require(start in STARTS, "快测起点")
    if start in SHORT_2717:
        return 2717
    if start in LONG_2525 + SHORT_2525:
        return 2525
    return 2397 if start in (2454, 2464, 2482, 2494, 2510, 2526, 2542, 2558, 2584) else 2316


def indexed(folder, start):
    controls = {2316: (2265, 2316), 2397: (2316, 2397), 2525: (2397, 2525), 2717: (2525, 2717)}[parent(start)]
    order = [*BUILDS[:12], *controls, *range(first(start), start)]
    if start in SHORT_2525 + SHORT_2717:
        order = [600, 813, 1030, 1503, 1642, parent(start), *range(first(start), start)]
    out = {}
    for k, seed in enumerate(SEEDS):
        n = start+k
        rows = table(folder, f"quick-{n}.csv", FIELDS, ("steady", "mixed"))
        for (mode, length), frame in validate_frame(rows, n, seed, order).items():
            out[seed, mode, length] = frame
    require(len(out) == 16, "配对缺失")
    return out


def frames(folder, start):
    return list(indexed(folder, start).values())


def control_for(start, build):
    require(first(start) <= build < start, "构建超出本轮")
    if start == 2929:
        return 2920 if build < 2923 else 2926
    if start == 2788:
        return 2779 if build < 2782 else 2785
    if start == 2761:
        pos = (build-first(start)) % 6
        return build - 1 if pos % 3 else (build - 3 if pos else parent(start))
    if start == 2745:
        pos = (build-first(start)) % 6
        return build-(0, 1, 1, 3, 1, 1)[pos]
    if start == 2729:
        pos = (build-first(start)) % 6
        return build-(0, 1, 1, 1, 4, 1)[pos]
    if start in (2558, 2584):
        return build - build % 2
    if start == 2494:
        return 2486
    if start == 2399:
        return build - 3 if (build-first(start)) % 6 >= 3 else build
    if start in (2409, 2464, 2482):
        return build - 3 if build >= start-3 else parent(start)
    if start == 2454:
        pos = (build-first(start)) % 6
        return (parent(start), parent(start), parent(start), build-3, build-2, build-2)[pos]
    width = 3 if start in (2383, 2526, 2542, 2629, 2661, 2709, 2830, 2846, 2901, 2945, 2977, 2993, 3009, 3026) else 6
    return start-12 + width*((build-start+12)//width)


def paired(rows, first, second):
    groups = [[r[first][j] - r[second][j] for r in rows] for j in (0, 1)]
    return tuple(round(mean(diff), 3) for diff in groups) + tuple(
        sum(x > 0 for x in diff) for diff in groups)


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    for start in STARTS:
        if not (root / f"quick-{start}.csv").exists():
            continue
        records = frames(root, start)
        for i in range(first(start), start):
            control = control_for(start, i)
            print(i, "对父本", *paired(records, parent(start), i),
                  "对配对项", *paired(records, control, i))
