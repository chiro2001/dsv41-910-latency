"""在统一表父本下复核两组六种策略和改变代码位置后的对照。"""
from pathlib import Path
from statistics import mean

from breadth import FIELDS
from crossover import BUILDS, SEEDS, validate_frame
from verify import table, require


def frames(folder, start):
    require(start in (2347, 2363), "快测起点")
    order = [*BUILDS[:12], 2265, 2316, *range(start-12, start)]
    out = []
    for k, seed in enumerate(SEEDS):
        n = start+k
        rows = table(folder, f"quick-{n}.csv", FIELDS, ("steady", "mixed"))
        out.extend(validate_frame(rows, n, seed, order).values())
    require(len(out) == 16, "配对缺失")
    return out


def paired(rows, first, second):
    groups = [[r[first][j] - r[second][j] for r in rows] for j in (0, 1)]
    return tuple(round(mean(diff), 3) for diff in groups) + tuple(
        sum(x > 0 for x in diff) for diff in groups)


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    for start in (2347, 2363):
        if not (root / f"quick-{start}.csv").exists():
            continue
        records = frames(root, start)
        for i in range(start-12, start):
            control = start-12 if i < start-6 else start-6
            print(i, "对父本", *paired(records, 2316, i),
                  "对组内首项", *paired(records, control, i))
