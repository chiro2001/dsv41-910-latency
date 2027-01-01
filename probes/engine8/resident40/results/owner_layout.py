"""复核 W1 本路转置、提前许可与代码位置的条件收益。"""
from itertools import product
from pathlib import Path
from statistics import mean

from breadth import FIELDS
from crossover import BUILDS, SEEDS, validate_frame
from verify import table

ORDER = [*BUILDS[:12], 2265, 2267, *range(2305, 2317)]
LAYOUTS = ("原位分片", "紧凑分片", "统一表")


def load(folder):
    rows = []
    for i, seed in enumerate(SEEDS):
        run = 2317 + i
        raw = table(folder, f"quick-{run}.csv", FIELDS, ("steady", "mixed"))
        rows.extend(validate_frame(raw, run, seed, ORDER).values())
    return rows


def effects(rows):
    for aligned, layout, early in product(range(2), range(3), range(2)):
        n = 2305 + 6*aligned + 2*layout + early
        parent = (1965, 2265)[early]
        delta = [[r[parent][j] - r[n][j] for r in rows] for j in (0, 1)]
        yield n, parent, LAYOUTS[layout], aligned, *(round(mean(d), 3) for d in delta), \
            *(sum(x > 0 for x in d) for d in delta), *(round(min(d), 3) for d in delta)


if __name__ == "__main__":
    for result in effects(load(Path(__file__).resolve().parent)):
        print(*result)
