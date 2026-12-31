"""离线配对八路 check/on 请求和已裁剪的 single 稳态间隔。"""

import math
import re
from statistics import mean
from typing import NamedTuple


LIMITS = {128: 512, 2048: 0}
SEEDS = range(77, 81)
KEYS = {(length, seed) for length in LIMITS for seed in SEEDS}


class _Request(NamedTuple):
    prompt_sha256: str
    output_sha256: str
    counters: dict
    signature: list
    epoch: int
    steps: int


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _count(x):
    return type(x) is int and x >= 0


def _positive(x):
    return type(x) in (int, float) and math.isfinite(x) and x > 0


def _digest(x):
    return isinstance(x, str) and re.fullmatch("[0-9a-f]{64}", x) is not None


def _key(row):
    key = row["prompt"], row["seed"]
    _require(all(map(_count, key)) and key in KEYS and row["tokens"] == 256
             and _positive(row["temperature"]) and row["temperature"] == 1, "请求参数错误")
    return key


def _signature(rows, length):
    fields = ("t", "k", "new", "target_graph", "graph_limit", "draft_graph")
    signature = [tuple(row.get(k) for k in fields) for row in rows]
    _require(signature and signature[0] == (length, 0, 1, None, None, 5), "预填充入口错误")
    target = (6, 5, 0, 6, LIMITS[length], 5)
    idle = (0, 0, 0, None, None, None)
    n = signature.count(target)
    _require(n > 7 and signature[1:n+1] == [target] * n
             and all(s == idle for s in signature[n+1:]), "图回退、入口不连续或样本不足")
    return [(sig, row.get("upper")) for sig, row in zip(signature, rows)], n


def _rank(detail, mode, digest, epoch, steps):
    _require(detail["sha256"] == digest, "设备库不一致")
    _require(type(detail["instrumented"]) is bool and (mode == "check" or not detail["instrumented"]),
             "计时混入诊断插桩")
    for name in ("fallbacks", "fault_nonzero", "epoch_other_nonzero"):
        _require(_count(detail[name]) and detail[name] == 0, f"{name} 非零或缺少有效计数")
    epochs = detail["epochs"]
    _require(len(epochs) == 72 and all(_count(v) and v == epoch for v in epochs), "物理代次错误")

    # 联合头计数按进程累计，旧汇集的 joint 和 joint_refs 按请求累计。
    joint, ga = detail["joint"], detail["ga"]
    proof = [0, 0, epoch, epoch] if mode == "check" else []
    _require(joint["mode"] == mode and joint["proof"] == proof and all(map(_count, joint["proof"])),
             "联合头模式或逐位证明错误")
    for name, expected in (("seen", epoch), ("project", epoch), ("gather", epoch),
                           ("epoch", epoch), ("lanes", 48), ("errors", 0)):
        _require(_count(joint[name]) and joint[name] == expected, f"联合头 {name} 错误")
    for name, expected in (("joint", steps), ("calls", 0), ("errors", 0), ("preflight", 3),
                           ("joint_refs", steps if mode == "check" else 0),
                           ("generation", 3 + (epoch if mode == "check" else 0))):
        _require(_count(ga[name]) and ga[name] == expected, f"汇集 {name} 错误")


def _run(run, mode):
    epoch, digest = run["start_epoch"], run["sha256"]
    _require(_count(epoch) and _digest(digest), "无效起始代次或库摘要")
    result = {}
    for request in run["requests"]:
        key = _key(request)
        _require(key not in result and _digest(request["prompt_sha256"])
                 and _digest(request["output_sha256"]), "重复请求或无效摘要")
        ranks = sorted(request["details"], key=lambda d: d["rank"])
        _require([r["rank"] for r in ranks] == list(range(8))
                 and all(_count(r["rank"]) for r in ranks), "缺路或重复 rank")
        signature, steps = _signature(ranks[0]["rows"], key[0])
        epoch += steps
        _require(epoch < 2**31 // 40, "代次溢出")
        for r in ranks:
            _require(_signature(r["rows"], key[0])[0] == signature, "跨路图序列不一致")
            _rank(r, mode, digest, epoch, steps)

        counters = request["counters"]
        drafts = counters["vllm:spec_decode_num_drafts"]
        accepted = counters["vllm:spec_decode_num_accepted_tokens"]
        _require(all(map(_count, counters.values())) and drafts in (steps, steps - 1)
                 and accepted <= 5 * drafts and counters["vllm:spec_decode_num_draft_tokens"] == 5 * drafts,
                 "草稿轮数或接受计数错误")
        result[key] = _Request(request["prompt_sha256"], request["output_sha256"], counters,
                               signature, epoch, steps)
    _require(result.keys() == KEYS, "请求未覆盖两档各四个种子")
    return result


def _samples(single, production, digest):
    samples = {}
    for row in single:
        key = _key(row)
        request = production[key]
        steps = request.steps
        _require(row["library_sha256"] == digest and row["instrumented"] is False,
                 "single 库不匹配或混入插桩")
        _require(key not in samples and row["mode"] == "single", "重复请求或非 single 计时")
        _require(row["sha256"] == request.output_sha256 and row["counters"] == request.counters
                 and all(map(_count, row["counters"].values())), "single 输出或接受计数不匹配")
        _require(len(row["coverage"]) == 8, "single 覆盖缺路")
        for coverage in row["coverage"]:
            for name in ("eligible", "joined", "single", "fallback", "checked",
                         "audited", "captures", "table_checks"):
                expected = {"eligible": steps, "joined": steps, "single": steps - 1}.get(name, 0)
                _require(_count(coverage[name]) and coverage[name] == expected, f"single {name} 错误")
        # n 次连续 T6 有 n-1 个相邻入口间隔。记录数组已经逐请求去掉首尾各三个。
        values = row["step_ms"]
        _require(len(values) == steps - 7 and all(map(_positive, values)), "稳态间隔数量或取值错误")
        samples[key] = values
    _require(samples.keys() == KEYS, "single 覆盖不全")
    return samples


def audit_pair(check, on, single):
    """校验两个连续请求序列，再按输入长度汇总 single。字段约定见 README。"""
    _require(check["sha256"] == on["sha256"], "check/on 设备库不同")
    reference = _run(check, "check")
    production = _run(on, "on")
    _require(reference == production, "check/on 请求、输出、计数、入口或代次不一致")
    samples = _samples(single, production, on["sha256"])
    ttft = {_key(r): r["ttft_ms"] for r in on["requests"]}
    _require(all(map(_positive, ttft.values())), "无效首 token 时延")

    report = {}
    for length in LIMITS:
        keys = [(length, seed) for seed in SEEDS]
        steps = sorted(v for k in keys for v in samples[k])
        drafts = sum(production[k].counters["vllm:spec_decode_num_drafts"] for k in keys)
        accepted = sum(production[k].counters["vllm:spec_decode_num_accepted_tokens"] for k in keys)
        ms = mean(steps)
        report[length] = dict(n=len(steps), mean_ms=ms, p95_ms=steps[math.ceil(.95 * len(steps)) - 1],
                              normalized_tps=4661 / ms, acceptance=1 + accepted / drafts,
                              ttft_ms=mean(ttft[k] for k in keys),
                              by_seed={k[1]: len(samples[k]) for k in keys})
    return report
