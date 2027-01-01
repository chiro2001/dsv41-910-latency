"""按相同测量边界核对阶段差异。差值为正表示候选更快。"""
from pathlib import Path
from compare import select, compare
from verify import check_full, require, table

FIELDS = ("t6_us before_row_us row_us sampling_us before_draft_us "
          "before_t5_us t5_us draft_return_us before_next_us")
W1 = (1739, 1740)
JOINT = (1777, 1780, 1782, 1783, 1785, 1786, 1787, 1788, 1789, 1790, 1792, 1793)
RING = (1821, 1822, 1823, 1824)
PREFIX = (1866, 1867, 1868, 1869, 1874, 1875, 1876, 1877)
PAIRS = (
    (1074, 1280, (1188, 1206, 1211, 1232, 1261, 1278)),
    (1280, 1351, (1348, 1349)),
    (1280, 1475, (1454, 1472)),
    (1280, 1476, (1454, 1472)),
    (1475, 1556, (1531, 1533)),
    (1476, 1556, (1531, 1533)),
    (1475, 1589, (1531, 1533)),
    (1476, 1589, (1531, 1533)),
    (1556, 1665, (1647, 1648)),
    (1589, 1665, (1647, 1648)),
    (1556, 1692, (1647, 1648)),
    (1589, 1692, (1647, 1648)),
    (1665, 1776, W1),
    (1692, 1776, W1),
    (1665, 1781, W1),
    (1692, 1781, W1),
    (1776, 1791, JOINT),
    (1781, 1791, JOINT),
    (1776, 1808, JOINT),
    (1781, 1808, JOINT),
    (1776, 1826, RING),
    (1781, 1826, RING),
    (1776, 1827, RING),
    (1781, 1827, RING),
    (1776, 1879, PREFIX),
    (1781, 1879, PREFIX),
    (1776, 1880, PREFIX),
    (1781, 1880, PREFIX),
)


def collect(folder):
    check_full(folder)
    decoded = table(folder, "decode.csv",
                    "run build length intervals mean_ms p95_ms accepted_length norm_tps ttft_ms event_t6_ms event_t5_ms")
    official = {(r["run"], r["length"]): r for r in decoded}
    events = []
    for file in sorted(folder.glob("events-*.csv")):
        events.extend(table(folder, file.name, "run length clock ranks steps total_us " + FIELDS))
    seen = {}
    for e in events:
        key = e["run"], e["length"]
        full = official[key]
        clock = e["clock"]
        require(clock in (0, 1, 2) and (key, clock) not in seen, (key, clock))
        require(e["ranks"] == 8 and e["steps"] == 11, key)
        parts = [e[f] for f in FIELDS.split()]
        require(min(parts) >= 0 and abs(sum(parts) - e["total_us"]) < .0051, key)
        if clock == 0:
            for stage in ("t6", "t5"):
                require(abs(e[stage + "_us"] - 1000*full["event_" + stage + "_ms"]) < .011, key)
        seen[key, clock] = e
    expected = {(key, clock) for key in official if key[0] != 1006 for clock in range(3)}
    require(seen.keys() == expected, "时标组不完整")
    return official, {key: row for (key, clock), row in seen.items() if clock == 0}


def gaps(folder):
    official, events = collect(folder)
    for base, run, batches in PAIRS:
        frames = select(folder, batches)
        builds = [official[n, 128]["build"] for n in (base, run)]
        require(all(set(builds) <= row.keys() for row in frames.values()), batches)
        seeds, gains, _ = compare(frames, *builds)
        require(seeds == [77, 78, 79, 80], seeds)
        for idx, length in enumerate((128, 2048)):
            a, b = (base, length), (run, length)
            require(builds == [official[k]["build"] for k in (a, b)], run)
            step = 1000 * (official[a]["mean_ms"] - official[b]["mean_ms"])
            p95 = 1000 * (official[a]["p95_ms"] - official[b]["p95_ms"])
            t6, t5, total = (events[a][k] - events[b][k] for k in ("t6_us", "t5_us", "total_us"))
            yield base, run, length, gains[idx], gains[idx+2], t6, t5, total, step, p95, gains[idx]-step


if __name__ == "__main__":
    print("对照 候选 长度 连续 混排 T6 T5 事件总长 完整均值 完整P95 连续减完整，单位 µs")
    for base, run, length, *values in gaps(Path(__file__).resolve().parent):
        print(base, run, length, *(f"{x:+.2f}" for x in values))
