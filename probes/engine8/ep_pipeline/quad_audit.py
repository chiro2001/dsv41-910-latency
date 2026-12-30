"""核对四路或八路局部图。每次回放先取各路设备耗时最大值，再按帧取六次中位数。"""
from collections import defaultdict
import json
from math import ceil, isfinite
from pathlib import Path
from statistics import mean, median


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load(path, world=4):
    require(world in (4, 8), '仅支持四路或八路')
    lanes = []
    for rank in range(world):
        data = {}
        counts = defaultdict(int)
        with (Path(path)/f"times-{rank}.jsonl").open() as f:
            for line in f:
                length, step, total, arms = json.loads(line)
                require(type(length) is int and length in (128, 2048) and
                        type(step) is int and step == counts[length], "缺帧或帧号异常")
                require(type(total) is int and total >= 0, "累计命中数异常")
                require(isinstance(arms, list) and len(arms) >= 2, "没有对照或候选")
                require(all(isinstance(a, list) and len(a) == 6 and
                            all(type(t) in (int, float) and isfinite(t) and t > 0 for t in a)
                            for a in arms), "每帧每种方案应有六次有效回放")
                data[length, step] = (total, arms)
                counts[length] += 1
        require(set(counts) == {128, 2048} and all(16 <= n <= 19 for n in counts.values()),
                "请求长度或帧数缺失")
        lanes.append(data)
    require(all(x.keys() == lanes[0].keys() for x in lanes), "各路帧集合不同")
    layout = {}
    values = defaultdict(list)
    width = len(lanes[0][128, 0][1])
    for key in sorted(lanes[0]):
        length, step = key
        arms = lanes[0][key][1]
        require(len(arms) == width and all(x[key][1] == arms for x in lanes),
                "各路最大值或方案数不同")
        hits = tuple(x[key][0] - (x[length, step-1][0] if step else 0) for x in lanes)
        require(min(hits) >= 0 and (40 <= sum(hits) <= 40*36 if world == 4 else sum(hits) == 40*36), "各路命中增量异常")
        layout[key] = hits
        values[length].append([median(a) for a in arms])
    return layout, values


def expected_hits(routes, world=4):
    """四路选择包含不同专家最多的分片的一组，八路涵盖两组。均保留重复命中。"""
    import numpy as np

    require(world in (4, 8), '仅支持四路或八路')
    expected = {}
    for length in (128, 2048):
        array = np.load(routes[length], allow_pickle=False)
        require(array.ndim == 4 and array.shape[1:] == (40, 6, 6) and 16 <= len(array) <= 19
                and array.dtype.kind in "iu" and array.min() >= 0 and array.max() < 384,
                "八路路由形状或编号异常")
        require((np.diff(np.sort(array.astype(np.int32), axis=-1), axis=-1) > 0).all(),
                "同一行出现重复专家")
        for step, frame in enumerate(array):
            if world == 8:
                hits = np.bincount(frame.astype(np.int32).ravel()//48, minlength=8)
                expected[length, step] = tuple(map(int, hits))
                continue
            counts = [0]*4
            for layer in frame:
                ids = layer.astype(np.int32).ravel()
                shard = np.bincount(np.unique(ids)//48, minlength=8).argmax()
                group = shard//4
                for expert in ids[ids//192 == group]:
                    counts[(expert//48) % 4] += 1
            expected[length, step] = tuple(map(int, counts))
    return expected


def compare(paths, routes, world=4):
    """每个路径为同种子的一个输出目录，先检查每帧各路的有效行数。"""
    cases = [load(p, world) for p in paths]
    require(len(cases) > 0, "需要回放结果")
    layout, data = cases[0]
    require(layout == expected_hits(routes, world), "帧命中与输入路由不一致")
    result = []
    for other, values in cases:
        require(other == layout and len(values[128][0]) == len(data[128][0]), "负载或方案数不配对")
        case = {}
        for length, rows in values.items():
            ctrl = [row[0] for row in rows]
            case[length] = [
                dict(n=len(col), mean_ms=mean(col), p95_ms=sorted(col)[ceil(.95*len(col))-1],
                     delta_us=mean(1000*(t-c) for t, c in zip(col, ctrl)),
                     wins=sum(t < c for t, c in zip(col, ctrl)))
                for col in zip(*rows)
            ]
        result.append(case)
    return result


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("short", help="短输入路由数组")
    parser.add_argument("long", help="长输入路由数组")
    parser.add_argument("cases", nargs="+", help="同种子的回放目录，按传入顺序汇总")
    parser.add_argument("--world", type=int, choices=(4, 8), default=4)
    args = parser.parse_args()
    print(json.dumps(compare(args.cases, {128: args.short, 2048: args.long}, args.world),
                     allow_nan=False, indent=2))
