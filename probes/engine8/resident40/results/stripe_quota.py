"""同代码分工对照。先看各自批内的差值，单独列出直接父版本和正式基准。"""
from pathlib import Path
from statistics import mean

from compare import CASES, compare, select
from stripe_release import check_assignment, split
from verify import require

QUOTAS = {1994: 5, 1995: 1, 1996: 2, 1997: 3, 1998: 4, 1999: 1}


def paired(frames, base, arm):
    require(len(frames) == 16 and all({base, arm} <= d.keys() for d in frames.values()),
            "对照缺少同帧样本")
    seeds, gains, worst = compare(frames, base, arm)
    require(seeds == [77, 78, 79, 80], "种子不全")
    wins = sum(values[base][0] > values[arm][0] for values in frames.values())
    return gains[:4], wins, worst


def analyze(frames):
    control, _, _ = paired(frames, 1965, 1994)
    out = {}
    for arm, quota in QUOTAS.items():
        primary, helper = split(arm == 1999, quota)
        check_assignment(primary, helper, quota)
        direct, _, _ = paired(frames, 1965, arm)
        relative, wins, tails = paired(frames, 1994, arm)
        require(all(abs(a - b - c) < 1e-6 for a, b, c in zip(direct, control, relative)),
                "分工差值不闭合")
        out[arm] = dict(primary=len(primary), helper=len(helper), gain=relative, wins=wins,
                        worst=tails, parent=direct)
    return out


def report(folder):
    batch = select(folder, range(2000, 2004))
    static = select(folder, range(1990, 1994))
    results = analyze(batch)
    print("单位 µs，列顺序", CASES)
    for arm, row in results.items():
        print(arm, "收件与辅助", row["primary"], row["helper"],
              "相对同代码对照", *[round(x, 2) for x in row["gain"]],
              "均值胜出帧", row["wins"], "最差均值与 P95", *[round(x, 2) for x in row["worst"]],
              "对直接父版本", *[round(x, 2) for x in row["parent"]])
    for a, b, label in ((1988, 1989, "独立编译"), (1995, 1999, "同设备代码")):
        frames = static if a == 1988 else batch
        gap, _, _ = paired(frames, b, a)
        print(label, "首标记相对尾标记", *[round(x, 2) for x in gap], "四格等权", round(mean(gap), 2))


if __name__ == "__main__":
    report(Path(__file__).resolve().parent)
