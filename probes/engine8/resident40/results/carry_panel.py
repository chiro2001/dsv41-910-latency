"""在 W2 的 L1 区间之外预装下一层的一块权重，核对流量和代价假设。"""
from itertools import product
from pathlib import Path
from statistics import mean

from verify import require, table

FIELDS = ("probe length seed hbm_kib l1_kib hbm_gb_s panel_budget_us "
          "cost0_us cost50_us cost100_us gain50_us")
ORDINARY = tuple(i for i in range(40) if i not in (0, 13, 39))
LENGTHS = (128, 2048)
CAPACITY = {96: 128, 120: 120}


def bounds(kib, a_slots=1):
    """单个矩阵核。检查以 KiB 表示的半开区间。"""
    require(kib in CAPACITY and a_slots in (1, 2), "形状")
    panel = 0 if kib == 96 else 392
    start = 128 if kib == 96 else 0
    regions = [(panel, panel+CAPACITY[kib])]
    sizes = (18*a_slots, 180, 180, 3, 3)
    for size in sizes:
        regions.append((start, start+size))
        start += size
    regions.sort()
    require(all(0 <= i < j <= 512 for i, j in regions), "超出 L1")
    require(all(b <= c for (_, b), (c, _) in zip(regions, regions[1:])), "L1 覆盖")
    return regions


def prefetches():
    for layer, core in product(ORDINARY, range(19)):
        require(layer+1 not in (0, 1, 14) and layer+1 < 40, "跨越特殊入口")
        yield layer+1, core


def budget(kib, gb_s):
    require(kib in CAPACITY and gb_s > 0, "带宽或片大小")
    bounds(kib)
    # Model padded L1 traffic separately. Rates are hypotheses for one DIE.
    count = len(list(prefetches()))
    return 1024 * count * max(kib/(1000*gb_s), CAPACITY[kib]/1_800_000)


def review(rows):
    pairs = set(product(LENGTHS, (77, 79), CAPACITY, (1100, 1420, 1700)))
    result = {}
    for r in rows:
        key = tuple(r[k] for k in ("length", "seed", "hbm_kib", "hbm_gb_s"))
        require(r["probe"] == 1658 and key in pairs, "档位、负载或场景重复")
        pairs.remove(key)
        length, seed, width, bw = key
        total = budget(width, bw)
        require(abs(total-r["panel_budget_us"]) < .000001 and
                r["l1_kib"] == CAPACITY[width], "流量")
        a, b, c = (r[f"cost{x}_us"] for x in (0, 50, 100))
        require(0 <= c <= b <= a <= total+.000001, "代价次序")
        require(abs(total*.5-b-r["gain50_us"]) < .000002, "节省量")
        if bw == 1420:
            result.setdefault((width, length), []).append(r["gain50_us"])
    require(not pairs, "场景不全")
    return {key: round(mean(v), 3) for key, v in result.items()}



def compare_predictions(folder):
    from flat_pairs import indexed, paired

    forecast = review(table(folder, "pressure-2382.csv", FIELDS))
    measured = indexed(folder, 2383)
    for base in (2371, 2374, 2377, 2380):
        width = 96 if base in (2371, 2377) else 120
        for length in LENGTHS:
            for seed_group in ((77, 79), (78, 80)):
                sample = [v for (s, _, n), v in measured.items() if s in seed_group and n == length]
                require(len(sample) == 4, '配对缺失')
                for shift in (1, 2):
                    yield (base, base+shift, width, length, *seed_group, forecast[width, length],
                           *paired(sample, base, base+shift), *paired(sample, 2316, base+shift))


if __name__ == "__main__":
    import csv
    import sys
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("control early width_kib length seed1 seed2 prediction_us "
                     "mean_us p95_us mean_wins p95_wins "
                     "parent_mean_us parent_p95_us parent_mean_wins parent_p95_wins").split())
    writer.writerows(compare_predictions(Path(__file__).resolve().parent))
