"""复核逐种子草稿后继对照，隔离前驱和后继区间。"""

import csv
import math
import sys
from itertools import product
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
METRICS = ("t6", "prev", "after_prev", "next", "t6_next", "t6_p95", "t6_next_p95")
HEADER = ["run", "mode", "build", "length", "seed", "order", "n"] + [
    key + "_us" for key in METRICS
] + ["t6_wins", "t6_next_wins"]
SEEDS = (77, 78, 79, 80)
CELLS = list(product(("steady", "mixed"), (128, 2048)))
LIBS = (600, 813, 853, 1017, 1018, 1030, 1031, 1186, 1347, 1411, 1451, 1452)


def load(path):
    table = {}
    identity = set()
    with path.open(encoding="utf-8", newline="") as f:
        rows = csv.DictReader(f)
        assert rows.fieldnames == HEADER
        for r in rows:
            assert None not in r and int(r["n"]) == 12
            assert r["mode"] in ("plain", "original", "fan")
            identity.add((int(r["run"]), r["mode"]))
            build = int(r["build"])
            key = build, r["order"], int(r["length"]), int(r["seed"])
            assert key not in table
            values = tuple(float(r[col + "_us"]) for col in METRICS)
            wins = int(r["t6_wins"]), int(r["t6_next_wins"])
            assert all(0 <= count <= 12 for count in wins)
            assert build != 1186 or wins == (0, 0)
            assert all(0 <= x < 100000 and math.isfinite(x) for x in values)
            # 逐路相加后取最大值的均值不大于逐项取最大值之和。
            t6, prev, _, after, joint, p95, jp95 = values
            assert max(t6, after) - 0.2 <= joint <= t6 + after + 0.2
            assert jp95 >= p95 - 0.2
            if r["mode"] != "plain":
                assert min(prev, after) > 1
            table[key] = values + wins
    assert len(identity) == 1
    run, mode = identity.pop()
    assert path.name == f"lead-{run}.csv"
    assert set(table) == {(b, o, n, s) for b in LIBS for o, n in CELLS for s in SEEDS}
    return run, mode, table


def compare(table, build, order, length):
    rows = [table[build, order, length, s] for s in SEEDS]
    base = [table[1186, order, length, s] for s in SEEDS]
    gain = [[x[i] - y[i] for i in (0, 4)] for x, y in zip(base, rows)]
    return (mean(t for t, _ in gain), mean(j for _, j in gain),
            min(j for _, j in gain), sum(x[-1] for x in rows))


def main():
    if not __debug__:
        raise RuntimeError("请启用断言")
    files = [ROOT / f"lead-{int(n)}.csv" for n in sys.argv[1:]] or sorted(ROOT.glob("lead-*.csv"))
    assert files and len(set(files)) == len(files)
    print("批次 模式 构建 轮换 长度 主干节省 含后继节省 最差种子含后继节省 含后继胜数/48")
    for path in files:
        run, mode, table = load(path)
        for build in (1347, 1452):
            for order, length in CELLS:
                t, j, least, wins = compare(table, build, order, length)
                print(run, mode, build, order, length, f"{t:+.2f} {j:+.2f} {least:+.2f} {wins}/48")


if __name__ == "__main__":
    main()
