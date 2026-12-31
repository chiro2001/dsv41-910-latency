"""从同帧实测筛选候选。先按种子等权，再分别看最弱条件和最慢单帧。"""
import argparse
from collections import Counter
from pathlib import Path
from statistics import mean

from compare import CASES, compare, select
from verify import require


def screen(frames, base, seeds, shared=False):
    """允许分批测量。shared 要求每个候选与对照均出现在所有指定帧。"""
    require(bool(frames) and seeds, "缺少帧或种子")
    require(all(base in row for row in frames.values()), "有批次缺少对照")
    require({k[1] for k in frames} == set(seeds), "指定种子与帧集合不一致")
    reports = []
    for build, size in sorted(Counter(b for row in frames.values() for b in row).items()):
        if build == base or (shared and size != len(frames)):
            continue
        coverage, gains, worst = compare(frames, base, build)
        batches = sorted({run for (run, *_), row in frames.items() if build in row})
        for batch in batches:
            keys = {(s, m, length) for (r, s, m, length), row in frames.items()
                    if r == batch and build in row}
            require(keys == {(s, m, l) for r, s, *_ in frames if r == batch for m, l in CASES},
                    ("批内缺帧", batch, build))
        complete = coverage == sorted(seeds)
        clean = min(worst) >= 0 and min(gains[:4]) > 0
        reports.append(dict(build=build, batches=batches, seeds=coverage, groups=size,
                            gains=gains, worst=worst, floor=min(gains[:4]),
                            p95=min(gains[4:]), average=mean(gains[:4]),
                            complete=complete, clean=clean, frontier=False))
    # 使用连续/混排、短/长的最小均值改善、最小 P95 改善和最差单帧两项指标。
    def dominates(a, b):
        da = (a["floor"], a["p95"], *a["worst"])
        db = (b["floor"], b["p95"], *b["worst"])
        return da != db and all(x >= y for x, y in zip(da, db))

    stable = [r for r in reports if r["complete"] and r["clean"]]
    for item in stable:
        item["frontier"] = not any(dominates(other, item) for other in stable)
    return sorted(reports, key=lambda r: (r["complete"], r["clean"], r["frontier"],
                                          r["floor"], r["average"]), reverse=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", nargs="+", type=int)
    p.add_argument("--base", required=True, type=int)
    p.add_argument("--shared", action="store_true", help="只看每批都有的构建")
    args = p.parse_args()
    frames = select(Path(__file__).resolve().parent, args.runs)
    seeds = {k[1] for k in frames}
    print("构建 状态 种子数 批数 最小均值 最小P95 最差帧均值 最差帧P95 四条件均值，单位 µs")
    for r in screen(frames, args.base, seeds, args.shared):
        state = ("待补" if not r["complete"] else "回退" if not r["clean"] else
                 "前沿" if r["frontier"] else "通过")
        print(r["build"], state, len(r["seeds"]), len(r["batches"]),
              *(f"{v:+.2f}" for v in (r["floor"], r["p95"], *r["worst"], r["average"])))


if __name__ == "__main__":
    main()
