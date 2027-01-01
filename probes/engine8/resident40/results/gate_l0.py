"""从门控投影的第二次会合估计向 L0B 提前装入的条件收益。"""
from itertools import product
from pathlib import Path
from statistics import mean

from verify import table, require

FIELDS = ("run probe build length seed kib mte1_gb_s service_us slack_us spill_us "
          "exposed0_us exposed50_us exposed100_us")


def check(rows):
    pending = set(product((128, 2048), (77, 79), (32, 64), (1800, 2400, 3000)))
    predicted = {}
    slack = {}
    for r in rows:
        key = tuple(r[k] for k in ("length", "seed", "kib", "mte1_gb_s"))
        require(key in pending, "场景重复或不在范围")
        pending.remove(key)
        length, seed, amount, rate = key
        require((r["run"], r["probe"], r["build"]) == (1893, 1892, 1862), "采样父本")
        work = 40*amount*1024*24/(rate*1000)
        require(abs(work-r["service_us"]) < .000001, "片大小或服务率")
        room, spill = r["slack_us"], r["spill_us"]
        require(slack.setdefault((length, seed), room) == room and room >= 0, "原始余量变化")
        require(max(work-room, 0)-.000002 <= spill <= work+.000001, "传输剩余代价")
        a, b, c = [r[f"exposed{x}_us"] for x in (0, 50, 100)]
        require(-work-.000001 <= a <= 0 and a <= b <= c <= work+.000001
                and b-a <= work/2+.000002, "提前量范围")
        if rate == 2400:
            predicted.setdefault((int(length), int(amount)), []).append(b)
    require(not pending, "缺少场景")
    return {k: round(mean(v), 3) for k, v in predicted.items()}


if __name__ == "__main__":
    print(check(table(Path(__file__).resolve().parent, "gate-l0-2424.csv", FIELDS)))
