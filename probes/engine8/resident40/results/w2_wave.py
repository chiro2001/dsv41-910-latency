"""每轮在 12 对矩阵核之间独立轮换 W2 任务，保持两个半行始终成对。"""
from verify import require


def slot(core, wave, offsets):
    require(0 <= core < 24 and wave in range(3), "核与波次")
    require(len(offsets) == 2 and all(0 <= x < 12 for x in offsets), "轮转幅度")
    shift = (0, *offsets)[wave]
    return 24*wave + (core+2*shift)%24


def assign(jobs, offsets):
    require(len(jobs) == 24 and all(len(v) <= 3 for v in jobs), "任务规模")
    out = []
    for i in range(24):
        tasks = []
        for j in range(3):
            q = slot(i, j, offsets) % 24
            if j < len(jobs[q]):
                tasks.append(jobs[q][j])
        out.append(tasks)
    require(sorted(x for v in out for x in v) == sorted(x for v in jobs for x in v), "轮转覆盖")
    return out


def report(folder):
    from itertools import product
    from statistics import mean
    from verify import table
    fields = "seed length second third gain_us gain_fast_us gain_late_us"
    rows = table(folder, "waves-3013.csv", fields)
    keys = ("seed", "length", "second", "third")
    identity = {tuple(r[k] for k in keys) for r in rows}
    require(len(rows) == len(identity) and identity == set(product(
        (77, 78, 79, 80), (128, 2048), range(12), range(12))), "搜索缺项")
    for a, b in product(range(12), repeat=2):
        group = [r for r in rows if (r["second"], r["third"]) == (a, b)]
        gains = [mean(r[name] for r in group if r["seed"] in seeds)
                 for seeds in ((77, 79), (78, 80)) for name in fields.split()[-3:]]
        yield a, b, *gains
