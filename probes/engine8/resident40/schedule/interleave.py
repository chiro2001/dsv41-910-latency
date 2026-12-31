"""单批次 T6 交错筛选。每项计时为一路的一次调用，单位 µs。"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from math import isfinite
from statistics import mean, median
from typing import NamedTuple


class Launch(NamedTuple):
    round: int
    name: str
    mode: str


def williams(names):
    """按正反顺序发射。每轮的首个混排样本以自己为前驱。"""
    n = len(names)
    if n < 2 or len(set(names)) != n or not all(isinstance(x, str) and x for x in names):
        raise ValueError("至少需要两个不同的版本名")
    offsets = [0]
    for j in range(1, n):
        offsets.append((j + 1) // 2 if j % 2 else -j // 2)
    plan = []
    for shift in range(n if n % 2 else n // 2):
        row = [names[(shift + x) % n] for x in offsets]
        for direction, order in enumerate((row, row[::-1])):
            rep = 2 * shift + direction
            plan.append(Launch(rep, order[0], "warmup"))
            for name in order:
                plan.append(Launch(rep, name, "mixed"))
                plan.append(Launch(rep, name, "steady"))
    return tuple(plan)


@dataclass(frozen=True)
class RankLog:
    rank: int
    # (输入长度, 种子, 帧号)，同一批次冻结权重和版本。
    frame: tuple[int, int, int]
    inputs: bytes
    route: bytes
    # 各版本计时前后的路由与末端输出，按 names 顺序存放。
    before: tuple[tuple[bytes, bytes], ...]
    after: tuple[tuple[bytes, bytes], ...]
    # 包含预热，时长只在 mixed 和 steady 填写。
    events: tuple[tuple[Launch, float | None], ...]


def _reduce(logs, plan, n):
    if (len(logs) != 8 or any(type(x.rank) is not int for x in logs)
            or sorted(x.rank for x in logs) != list(range(8))):
        raise ValueError("需要八个不同的逻辑路")
    first = logs[0]
    length, _, _ = first.frame
    if length not in (128, 2048) or any(type(k) is not int or k < 0 for k in first.frame):
        raise ValueError("帧标识错误")
    for log in logs:
        if (log.frame, log.inputs, log.route) != (first.frame, first.inputs, first.route):
            raise ValueError("各路输入或路由不一致")
        if not all(isinstance(x, bytes) and x for x in (log.inputs, log.route)):
            raise ValueError("缺少输入或路由")
        if len(log.before) != n or log.after != log.before:
            raise ValueError("前后验算缺失或不一致")
        if any(len(item) != 2 for item in log.before):
            raise ValueError("验算记录缺字段")
        output = log.before[0][1]
        if not isinstance(output, bytes) or not output or log.before != ((log.route, output),) * n:
            raise ValueError("同路版本间路由或输出不一致")
        if len(log.events) != len(plan):
            raise ValueError("调用次数不符")
    times = defaultdict(list)
    for i, call in enumerate(plan):
        samples = []
        for log in logs:
            actual, us = log.events[i]
            if actual != call:
                raise ValueError("入队次序不符")
            if call.mode == "warmup":
                if us is not None:
                    raise ValueError("预热不计时")
            elif type(us) not in (int, float) or not isfinite(us) or us <= 0:
                raise ValueError("无效计时")
            else:
                samples.append(us)
        if samples:
            times[call.mode, call.name].append(max(samples))
    return times


def _p95(samples):
    # 快测沿用线性插值。正式整步验收另按最近秩计算。
    ordered = sorted(samples)
    lo, rem = divmod(95 * (len(ordered) - 1), 100)
    if not rem:
        return ordered[lo]
    return ordered[lo] + (ordered[lo + 1] - ordered[lo]) * rem / 100


def score(names, frames):
    """首个版本作对照。只合并同一批次，按候选、输入长度和前驱模式分组。"""
    plan = williams(names)
    seen = set()
    groups = defaultdict(list)
    for logs in frames:
        samples = _reduce(logs, plan, len(names))
        frame = logs[0].frame
        if frame in seen:
            raise ValueError("重复帧")
        seen.add(frame)
        for (mode, name), values in samples.items():
            if name != names[0]:
                reference = samples[mode, names[0]]
                groups[name, frame[0], mode].append((frame[1], reference, values))
    if not groups:
        raise ValueError("空批次")
    result = {}
    for key, rows in groups.items():
        gains = []
        tails = []
        by_seed = defaultdict(list)
        for seed, ref, candidate in rows:
            delta = [a - b for a, b in zip(ref, candidate)]
            gains.extend(delta)
            tails.append(_p95(ref) - _p95(candidate))
            by_seed[seed].append(mean(delta))
        seeds = {seed: mean(values) for seed, values in by_seed.items()}
        result[key] = dict(
            frames=len(rows), pairs=len(gains), wins=sum(x > 0 for x in gains),
            paired_gain_us=mean(gains), seed_gain_us=seeds,
            seed_equal_weight_us=mean(seeds.values()),
            p95_gain_by_frame_us=mean(tails),
            median_pair_us=median((a + b) / 2 for a, b in zip(gains[::2], gains[1::2])),
        )
    return result
