"""八路 40 层合成依赖回放。逻辑时钟从零开始，所有时长由调用方给出。"""
from math import isfinite
from typing import NamedTuple


class Task(NamedTuple):
    layer: int
    rank: int
    stage: str


class Span(NamedTuple):
    start: float
    end: float
    parents: tuple[Task, ...]


def replay(duration, *, prefetch=False):
    """按最早就绪时间排程。duration(Task) 返回正数，不隐含物理资源争用。"""
    spans = {}

    def add(stage, *parents):
        task = Task(layer, rank, stage)
        cost = duration(task)
        if not isfinite(cost) or cost <= 0:
            raise ValueError(f"无效时长 {task}")
        start = max((spans[p].end for p in parents), default=0)
        spans[task] = Span(start, start + cost, parents)
        return task

    for layer in range(40):
        headers = []
        for rank in range(8):
            prior = (Task(layer - 1, rank, "出口"),) if layer else ()
            residual = add("残差", *prior)
            # 普通层允许在上一层 W2 退休后读投影权重，特殊出口保留会合。
            if prefetch and layer not in (0, 1, 14):
                prior = (Task(layer - 1, rank, "W2"),)
            weights = add("读权重", *prior)
            projection = add("mHC", residual, weights)
            quant = add("归一量化", residual)
            qa = add("QA/KV", projection, quant)
            qb = add("QB", add("QA归一", qa))
            kv = add("KV写回", qa)
            attention = add("注意力", qb, kv)
            wo = add("WoB", add("WoA", attention))
            gate = add("门控", add("POST", wo))
            first = add("W1", gate)
            second = add("W2", first)
            prep = add("准备", first)
            send = add("发送", second, prep)
            headers.append(add("发布头", send))
        for rank in range(8):
            received = add("收齐", *headers)
            add("出口", received)
    return spans


def critical_path(spans):
    """由最慢出口沿最迟前驱回溯，平局保留其中一条。"""
    def finish(task):
        return spans[task].end

    node = max(spans, key=finish)
    path = [node]
    while spans[node].parents:
        node = max(spans[node].parents, key=finish)
        path.append(node)
    return path[::-1]
