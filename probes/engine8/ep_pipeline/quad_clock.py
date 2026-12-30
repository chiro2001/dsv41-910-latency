"""四路局部图的同路时标。仅统计 tick 和样本数，不比较不同设备的时钟原点。"""
import argparse
import json
from pathlib import Path

import numpy as np


def require(ok, message):
    if not ok:
        raise ValueError(message)


def inspect_lane(data, steps, cores):
    """单个逻辑路、一种方案。先检查全部帧，再从每个请求首尾各去三帧。"""
    require(data.dtype == np.int64 and data.shape == (2, 40, 38, 72, 3), "时标布局错误")
    require(cores in (20, 22, 24), "不支持的 W2 核数")
    total = sum(steps)
    require(len(steps) == 2 and all(type(n) is int and 7 <= n <= 19 for n in steps)
            and total < 38, "帧数与时标环不符")
    require(not data[:, :, total+1:].any() and not data[0, :, :, 24+cores:60].any()
            and not data[1, :, :, 60:].any(), "未分配的帧或核槽含有数据")

    def span(ring, first, count):
        part = data[ring, :, :total+1, first:first+count]
        require((part[:, 0, :, 0] == total).all(), "头部代号异常")
        epochs, start, end = np.moveaxis(part[:, 1:], -1, 0)
        require((epochs == np.arange(1, total+1)[None, :, None]).all(), "丢失或重复代号")
        require(((start > 0) & (end >= start)).all(), "核内时标倒置或缺失")
        return start.min(-1), end.max(-1)

    up, up_end = span(0, 0, 24)
    act, act_end = span(1, 0, 36)
    w2, w2_end = span(0, 24, cores)
    shared, shared_end = span(0, 60, 6)
    cube, cube_end = span(0, 66, 2)
    vector, vector_end = span(0, 68, 4)
    merge, end = span(1, 36, 24)
    for a, b in [(up_end, act), (act_end, w2), (shared_end, cube), (shared_end, vector),
                 (w2_end, merge), (cube_end, merge), (vector_end, merge),
                 (end[:-1], up[1:]), (end[:-1], shared[1:])]:
        require((a <= b).all(), "同路前后依赖不成立")
    starts = np.sort(data[0, :, 1:total+1, 24:24+cores, 1], axis=-1)
    last = starts[..., -1]
    metrics = dict(spread=last-w2, before_gap=np.diff(starts, axis=-1).argmax(-1)+1,
                   crosses_cube=(w2 < cube_end) & (last >= cube_end),
                   shared_later=np.maximum(cube_end, vector_end) > w2_end,
                   cube_after_w2=cube >= w2_end, shared_start=shared-up,
                   w2_duration=w2_end-w2, wait_merge=merge-w2_end, span=end-up)
    keep = np.r_[3:steps[0]-3, steps[0]+3:total-3]
    return {k: v[:, keep].ravel() for k, v in metrics.items()}


def summarize(records, threshold=200):
    require(len(records) > 0 and threshold >= 0, "缺数据或阈值非法")
    m = {k: np.concatenate([r[k] for r in records]) for k in records[0]}
    late = m["spread"] > threshold
    pos, n = np.unique(m["before_gap"][late], return_counts=True)
    return dict(samples=int(late.size), p95=float(np.percentile(m["spread"], 95)),
                threshold=threshold, late=int(late.sum()),
                before_gap=dict(zip(map(int, pos), map(int, n))),
                across_shared_cube_end=int((late & m["crosses_cube"]).sum()),
                shared_later=int(m["shared_later"].sum()),
                cube_after_w2=int(m["cube_after_w2"].sum()),
                mean_ticks={k: round(float(m[k].mean()), 2) for k in
                            ("shared_start", "w2_duration", "wait_merge", "span")})


def audit(first, second, candidate):
    require(candidate in (22, 24), "候选须为 22 或 24 核")
    records = {20: [], candidate: []}
    for root, steps in [(first, (18, 17)), (second, (17, 19))]:
        for lane in range(4):
            data = np.load(Path(root)/f"clock{lane}.npy", allow_pickle=False)
            require(data.shape == (2, 2, 40, 38, 72, 3), "需要一对时标环")
            for arm, cores in enumerate(records):
                records[cores].append(inspect_lane(data[arm], steps, cores))
    return {n: summarize(rows) for n, rows in records.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", help="两请求分别 18、17 帧的目录")
    parser.add_argument("second", help="两请求分别 17、19 帧的目录")
    parser.add_argument("candidate", type=int, choices=(22, 24))
    args = parser.parse_args()
    print(json.dumps(audit(args.first, args.second, args.candidate), indent=2))
