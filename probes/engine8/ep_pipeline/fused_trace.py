"""审计四路 W1、Wo_B 规约门控和独立专家规约的八路设备轨迹。"""
import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "deploy" / "ascend"))
from operators import read_csv
from weights import require
sys.path.pop(0)


# 相邻边界之间的本路时长。W1、激活与 W2 的跨度均包含到下一阶段的间隙。
STAGES = ("to_wo_b", "wo_b_to_gate", "gate_to_w1", "w1_to_activation",
          "activation_to_w2", "w2_to_combine", "combine")
INDEX = (2, 8, 20)
EXTRA = (24, 28, 32, 36)
ENGRAM = (1, 14)


def one(rows, a, b, key):
    hits = [i for i in range(a, b) if key in rows[i][1]]
    require(len(hits) == 1, f"区间内需要唯一的 {key}")
    return hits[0]


def extract(rows, length):
    """返回 [相邻轮次, 层, 观测项]，全程使用同一路的相对时间。"""
    require(length in (128, 2048), "仅支持两种固定输入长度")
    def points(prefix):
        return [i for i, (_, name, _) in enumerate(rows) if name.startswith(prefix)]

    up = points("Z7pair_upI")
    gate = points("Z9gate165_2I")
    act = points("Z8quad_act")
    end = points("ZN6epjoin10lx_ep8_sumILi6E")
    count, rem = divmod(len(up), 40)
    require(count >= 8 and not rem and len(up) == len(gate) == len(act) == len(end),
            "T6 层数、门控、W1、激活或规约数量不符")
    require(len(points("Z4sd84")) == count * 40 and len(points("prepare6")) == count,
            "共享下投影或草稿准备数量不符")
    # 首轮 T6 前可能有一轮预填充触发的 T5。Wo_B 和 W2 应同时覆盖这三个投影。
    extra = len(points("lx_wo8b")) - count * 43
    require(extra in (0, 3) and sum("lx_ep8_gemmILj2304" in r[1] for r in rows) == count * 43 + extra,
            "注意力与下投影的总数不符")
    require(len(points("Z9bridge147ILi6E")) == count * (34 if length == 128 else 30),
            "融合入口数量不符")
    start = np.array([t for t, _, _ in rows])
    finish = start + np.array([d for _, _, d in rows])
    require(np.isfinite(finish).all() and (finish >= start).all() and (np.diff(start) >= 0).all(),
            "设备时标无效")
    data = []
    for step in range(1, count):
        block = []
        for layer in range(40):
            i = step * 40 + layer
            a, b, c, d = gate[i], up[i], act[i], end[i]
            prev = end[i-1]
            require(prev < a < b < c < d, "相邻层次序不符")
            down = one(rows, c+1, d, "lx_ep8_gemmILj2304")
            shared = one(rows, a+1, d, "Z4sd84")
            pre = [rows[j][1] for j in range(prev+1, a)]
            proj = [j for j in range(prev+1, a) if rows[j][1] == "lx_wo8b"]
            if layer == 0:
                require(len(proj) == 4, "跨步缺少三个 T5 投影或首层 T6 投影")
                draft = one(rows, prev+1, a, "prepare6")
                require(rows[draft][1] == "prepare6" and draft < proj[0], "草稿入口不符")
            else:
                require(len(proj) == 1 and "prepare6" not in pre, "层内投影或草稿入口不符")
            bridge = layer not in (0, *INDEX, *ENGRAM) and (length == 128 or layer not in EXTRA)
            require(sum(k.startswith("Z9bridge147ILi6E") for k in pre) == int(bridge),
                    "融合层位置不符")
            edges = [finish[prev], start[proj[-1]], start[a], start[b], start[c],
                     start[down], start[d], finish[d]]
            durations = np.diff(edges)
            require(durations.min() >= 0 and finish[down] <= start[d]+.01
                    and finish[shared] <= start[d]+.01, "阶段倒序或分支越过合并入口")
            block.append([*durations, finish[down]-start[down], finish[shared]-finish[down]])
        elapsed = finish[end[step*40+39]] - finish[end[step*40-1]]
        require(math.isclose(sum(sum(v[:7]) for v in block), elapsed, abs_tol=.001),
                "相邻层跨度之和无法闭合")
        data.append(block)
    # N 轮有 N-1 个相邻间隔，各去首尾三个。首层的第一段包含上一轮尾部和完整草稿。
    return np.array(data[3:-3])


def summarize(samples):
    """对同一轮同一层，按 W1 开始到进入合并的本路跨度选择最慢路。"""
    require(len(samples) == 8 and all(x.shape == samples[0].shape for x in samples),
            "八路有效轮数不同")
    x = np.stack(samples)
    require(x.ndim == 4 and x.shape[1] and x.shape[2:] == (40, 9) and np.isfinite(x).all(),
            "缺少完整的分段时标")
    gap = x[..., 3:6].sum(-1)
    # 并列时取所有并列路的平均，避免选择倾向。
    slow = gap == gap.max(0)
    selected = (x * slow[..., None]).sum(0) / slow.sum(0)[..., None]
    delta = (selected-x.mean(0)).mean((0, 1))
    extra = (gap.max(0)-gap.mean(0)).mean()
    require(abs(delta[3:6].sum()-extra) < .001, "慢路分项不闭合")
    groups = dict(cross_step=[0], engram=ENGRAM, index=INDEX, short_bridge=EXTRA)
    groups["ordinary"] = sorted(set(range(40)).difference(*groups.values()))
    return dict(intervals=x.shape[1], layer_samples=gap[0].size,
                stages_us=dict(zip(STAGES, x[..., :7].mean((0, 1, 2)).tolist())),
                to_wo_b_us={k: float(x[:, :, ids, 0].mean()) for k, ids in groups.items()},
                slow_mean_gap_us=float(gap.max(0).mean()), mean_gap_us=float(gap.mean()),
                slow_excess_us=dict(zip(STAGES[3:6], delta[3:6].tolist())),
                slow_w2_kernel_excess_us=float(delta[7]), slow_lanes=int(slow.sum()),
                shared_finishes_later=int((x[..., 8] > 0).sum()),
                slow_shared_finishes_later=int((x[..., 8][slow] > 0).sum()))


def report(directory, length):
    return summarize([extract(read_csv(directory / f"rank{i}.csv")[0], length) for i in range(8)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("length", type=int, choices=(128, 2048))
    args = parser.parse_args()
    print(json.dumps(report(args.directory, args.length), indent=2, allow_nan=False))
