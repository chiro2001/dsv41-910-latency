"""以同一位置的矩阵复核长档注意力与 W1 策略的交互。正值表示节省微秒。"""
import argparse
from pathlib import Path

from compare import compare, select
from placement import summarize
from verify import require

ARMS = {
    "thin": (1817, 1832),
    "ring": (1818, 1834),
    "split": (1819, 1835),
    "split120": (1820, 1836),
    "ring120": (1838, 1837),
    "one": (1839, 1833),
}


def explain(frames, options):
    require(len(set(options)) == len(options) and set(options) <= ARMS.keys() - {"thin"},
            "分组重复或不在计划内")
    pairs = {0: ARMS["thin"], **{k: ARMS[k] for k in options}}
    matrix = summarize(frames, pairs)
    output = {}
    for k, cells in matrix["positions"].items():
        label = k or "thin"
        first, second = ARMS[label]
        for anchor in (1686, 1810):
            require(all(anchor in row for row in frames.values()), "缺少实际替换对照")
        output[label] = dict(w1=cells["placement"], attention=cells["prefetch"],
                             joint=cells["total"], interaction=cells["interaction"])
        for anchor in (1686, 1810):
            seeds, gains, worst = compare(frames, anchor, second)
            require(seeds == matrix["seeds"], "同帧种子不完整")
            output[label][str(anchor)] = dict(average=gains[:4], p95=gains[4:], worst=worst)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=int, nargs="+")
    parser.add_argument("--arms", nargs="+", default=list(ARMS)[1:])
    args = parser.parse_args()
    data = explain(select(Path(__file__).resolve().parent, args.runs), args.arms)
    print("分工 构建 项目  连续短/长、混排短/长的均值收益  最差帧均值/P95 收益 (µs)")
    for label, gains in data.items():
        print(label, "/".join(map(str, ARMS[label])))
        for key, x in gains.items():
            print(key, *(f"{v:+.2f}" for v in x["average"] + x["worst"]))
