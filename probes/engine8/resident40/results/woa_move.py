"""把两个 WoA 条带移动到空闲的两个矩阵核。"""
from pathlib import Path
from statistics import mean

from crossover import SEEDS
from verify import require, table

PAIRS = ((0, 1), (2, 3), (4, 5), (0, 5), (1, 4))
FIELDS = 'run seed length first second latest_fraction removed_us barrier_us'


def placement(pair):
    require(pair in PAIRS or pair == (), "核号组合")
    return {c: (pair[c-22] if c >= 22 else c)
            for c in range(22+len(pair)) if c not in pair}


def check(woa, wob, waits):
    require(set(waits) == set(range(6)), "注意力放行缺失")
    require(all(0 <= c < 24 for c in woa) and sorted(woa.values()) == list(range(22)), "WoA 写入")
    require(wob == {i: i for i in range(20)}, "WoB 必须预读到消费核")
    for c, tile in woa.items():
        require((tile == c or c >= 22) and (tile < 20 or tile == c), "条带布局")
    covered = []
    for tile in woa.values():
        col, width = (48*tile, 48) if tile < 20 else (960+(tile-20)*32, 32)
        covered.extend(range(col, col+width))
    require(sorted(covered) == list(range(1024)), "输出重叠或缺失")
    for c in wob:
        for h in range(4):
            end = 131072 + (h+1)*40960*2
            limit = 131072 + (h+1)*49152*2 if c in woa else 524288
            require(end <= limit, "权重覆盖未释放区域")


def report(root):
    rows = table(root, "woa-pairs-2949.csv", FIELDS)
    require(len(rows) == 40, "缺少记录")
    by = {}
    for r in rows:
        pair = (r['first'], r['second'])
        run, length = r['run'], r['length']
        require(pair in PAIRS and run in range(2472, 2476) and r['seed'] == SEEDS[run-2472], "回放组合")
        require(length in (128, 2048) and 0 <= r['latest_fraction'] <= 1 and
                0 <= r['removed_us'] < r['barrier_us'], "回放范围")
        group = by.setdefault((length, pair), {})
        require(run not in group, "重复")
        group[run] = r['removed_us']
    for length in (128, 2048):
        for p in PAIRS:
            yield length, *p, round(mean(by[length, p].values()), 3)


if __name__ == "__main__":
    for r in report(Path(__file__).resolve().parent):
        print(*r)
