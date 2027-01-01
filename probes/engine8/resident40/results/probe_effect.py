"""配对含时标与原设备代码，核对三种发送分工的诊断扰动。"""
from pathlib import Path
from statistics import mean

from release_cost import FIELDS, verify
from verify import require, table

PAIRS = {1: (2525, 2911), 36: (2723, 2912), 42: (2717, 2908)}
GAP = "run seed length sender parent probe plain_us marked_us gap_us"


def report(root):
    times = verify(table(root, "transition-2916.csv", FIELDS))
    rows = table(root, "perturb-2916.csv", GAP)
    require(len(rows) == 24, "三种分工、四种子和两档长度")
    for length in (128, 2048):
        for s, pair in PAIRS.items():
            part = [r for r in rows if r["sender"] == s and r["length"] == length]
            require(sorted(r["seed"] for r in part) == [77, 78, 79, 80], "种子缺失")
            for r in part:
                t = times[s, 12, r["seed"], length]
                require((r["parent"], r["probe"]) == pair and
                        r["run"] == t["run"] and r["probe"] == t["probe"], "配对关系")
                require(r["plain_us"] > 0 and r["marked_us"] > 0 and
                        abs(r["marked_us"]-r["plain_us"]-r["gap_us"]) < .000002, "耗时差")
            yield length, s, *(round(mean(r[k] for r in part), 3)
                               for k in ("plain_us", "marked_us", "gap_us"))


if __name__ == "__main__":
    for row in report(Path(__file__).resolve().parent):
        print(*row)
