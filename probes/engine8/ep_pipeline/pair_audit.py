"""离线核对八路 W1 分列实验。只输出聚合指标，不打印输入、输出与设备信息。"""
import argparse
import json
import math
from pathlib import Path
from statistics import mean
import sys

import prefix_lane

sys.path.insert(0, str(prefix_lane.ROOT / "deploy" / "ascend"))
import pair_outputs
sys.path.pop(0)


def require(test, msg):
    if not test:
        raise ValueError(msg)


def check_woa(hooks, mode):
    z = hooks["bridge_woa"]
    require(z["mode"] == "on" and (z["always"], z["short_only"], z["total"]) == (30, 4, 94),
            "注意力尾部融合覆盖不符")
    require((z["early_ahead"], z["late_ahead"], z["wo_mode"]) == (4, 4, 73)
            and z["weight_source"] == {"reuse": 34}, "预取或权重来源不符")
    a, b = z["audit"], hooks["join8"]["audit"]
    if mode == "on":
        require(a == b == {}, "正式计时混入注意力参考计算")
    else:
        require(a["wo_a"] == b["wo_a"] == 0
                and a["wo_a_calls"] == b["wo_a_calls"] == b["calls"] > 0, "Wo_A 对照失败或缺失")


def check_pair(details, mode, fused, prev, width=2, woa=False):
    require(width in (2, 4) and (width == 2 or fused), "协作宽度或门控配置不符")
    require(mode in ("on", "check") and len(prev) == 8, "计时模式或前序计数不符")
    ranks = sorted(details, key=lambda item: item["rank"])
    require([item["rank"] for item in ranks] == list(range(8)), "八路记录缺失或重复")
    hooks = [item["hooks"] for item in ranks]
    require(not any("p112" in h or "bridge121" in h for h in hooks), "禁止将逐核诊断作为正式计时")
    parts = [h["pair109"] for h in hooks]
    hits = [z["hits"] for z in parts]
    require(all(type(n) is int and n >= a for n, a in zip(hits, prev)), "命中计数回退")
    for i in range(0, 8, width):
        require(len(set(hits[i:i + width])) == 1, "协作组内有效行计数不一致")
    steps, rem = divmod(sum(hits), 40 * 36 * width)
    require(not rem and sum(hits) > sum(prev), "无法还原完整 T6 步数")
    for z, h in zip(parts, hooks):
        require(("bridge_woa" in h) == woa, "注意力尾部配置不符")
        if woa:
            check_woa(h, mode)
        require(z.get("gate_pair", False) is fused and z["prefetch"] == 0
                and z.get("width", 2) == width, "调度配置不符")
        require(z["capture"] == 120 and z["errors"] == [0] * 4, "捕图或逐位核对失败")
        calls = steps * 40 if mode == "check" else 0
        require(z["calls"] == calls, "逐层对照次数不符")
        if mode == "check":
            require(h["gate8"]["audit"]["calls"] == calls, "与门控调用数不一致")
    return hits, steps


def read_rows(path):
    with path.open() as f:
        return list(map(json.loads, f))


def intervals(records, length):
    rows = [row for row in records if row["prompt"] == length and row["mode"] == "single"]
    require([(row["tokens"], row["seed"], row["temperature"]) for row in rows]
            == [(256, s, 1) for s in range(77, 81)], "请求配置不符")
    values = [row["step_ms"] for row in rows]
    require(all(v and all(math.isfinite(x) and x > 0 for x in v) for v in values), "无效步时延")
    return values


def audit(root, ref, mode, fused, width=2, woa=False):
    ranks = prefix_lane.audit(root, mode, "dedicated")
    groups = pair_outputs.compare(ref, root)["groups"]
    require(all(x["rows"] == x["output_matches"] == x["counter_matches"] for x in groups.values()),
            "逐请求输出或接受计数不一致")
    count = sum(x["rows"] for x in groups.values())
    require(count == (37 if mode == "on" else 21), "配对数错误")
    rows = [json.loads((root / "canary.json").read_text())]
    rows += read_rows(root / "requests.jsonl") + read_rows(root / "prepare-events.jsonl")
    hits = [0] * 8
    for row in rows:
        hits, steps = check_pair(row["details"], mode, fused, hits, width, woa)
    t = json.loads((root / "prepare.json").read_text())
    require(t["weights"] == "dummy", "权重配置不符")
    for audit_row in (t, t["fused_audit"]):
        for key in ("", "long_"):
            require(audit_row[key + "greedy_match"] and audit_row[key + "checked_steps"] == [63] * 8,
                    "准备路径贪心校验失败")
    records = read_rows(root / "prepare.jsonl")
    coverage = 0
    for row in records:
        if row["mode"] == "off":
            continue
        require(len(row["coverage"]) == 8, "准备路径未覆盖八路")
        for item in row["coverage"]:
            require(item["fallback"] == 0 and item["eligible"] == item["joined"] > 0, "发生回退")
            coverage += item["joined"]
    out = dict(ranks=ranks, paired=count, coverage=coverage, steps=steps)
    for length in (128, 2048):
        info = t["lengths"][str(length)]
        require(info["same_output"] and info["same_counters"] and all(info["same_output"]) and all(info["same_counters"]), "准备模式间结果不一致")
        if mode != "on":
            continue
        a, b = intervals(records, length), intervals(read_rows(ref / "prepare.jsonl"), length)
        require(list(map(len, a)) == list(map(len, b)), "有效间隔数不一致")
        samples = sum(a, [])
        ms = mean(samples)
        p95 = sorted(samples)[math.ceil(len(samples) * .95) - 1]
        require(abs(ms - info["single"]["mean"]) < 1e-7 and p95 == info["single"]["p95"],
                "摘要与逐步时延不一致")
        out[length] = dict(n=len(samples), ms=round(ms, 5), p95=round(p95, 5),
                           tps=round(4661 / ms, 2), accepted=round(info["single"]["accept"], 4),
                           saved_us=[round((mean(y) - mean(x)) * 1000, 2) for x, y in zip(a, b)])
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("reference", type=Path)
    p.add_argument("mode", choices=("on", "check"))
    p.add_argument("--gate-pair", action="store_true")
    p.add_argument("--width", type=int, choices=(2, 4), default=2, help="每个 W1 协作组的路数")
    p.add_argument("--woa", action="store_true", help="核对 4+4 预取的核内 Wo_A")
    a = p.parse_args()
    print(json.dumps(audit(a.root, a.reference, a.mode, a.gate_pair, a.width, a.woa)))
