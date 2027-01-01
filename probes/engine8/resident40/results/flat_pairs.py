"""在统一表父本下复核多组策略和改变代码位置后的对照。"""
from pathlib import Path
from statistics import mean

from breadth import FIELDS
from crossover import BUILDS, SEEDS, validate_frame
from verify import table, require


STARTS = (2347, 2363, 2383, 2399, 2409)


def first(start):
    require(start in STARTS, "快测起点")
    return start - (6 if start == 2409 else 12)


def indexed(folder, start):
    order = [*BUILDS[:12], 2265, 2316, *range(first(start), start)]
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
    if start == 2399:
        return build - 3 if (build-first(start)) % 6 >= 3 else build
    if start == 2409:
        return build - 3 if build >= 2406 else 2316
    width = 3 if start == 2383 else 6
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
            print(i, "对父本", *paired(records, 2316, i),
                  "对配对项", *paired(records, control, i))
