"""在同一台机器上的 2 或 8 个逻辑设备测量 W2 收尾、HCCL 和下一层投影。"""
import argparse
from datetime import timedelta
import hashlib
import json
import os
from pathlib import Path
import random
import sys

import numpy as np

from cases import H, OUTPUTS, equal, ffn, rank_sum, roll_buffers, roll_inputs, verify
from native import DEFAULT, consumer, producer


METHODS = ("native", "gather", "fused")


def summary(samples):
    """同一轮按 rank 取最大本地间隔。保留原始样本，单位为微秒/边界。"""
    if (samples.ndim != 3 or samples.shape[0] not in (2, 8) or samples.shape[2] != len(METHODS)
            or not samples.shape[1] or not np.isfinite(samples).all() or (samples <= 0).any()):
        raise ValueError("计时样本无效")
    tail = samples.max(axis=0)
    result = {}
    for i, method in enumerate(METHODS):
        x = tail[:, i]
        result[method] = dict(mean_us=float(x.mean()), p50_us=float(np.median(x)),
                              p95_us=float(np.percentile(x, 95)), per_rank_us=samples[:, :, i].tolist())
    result["fused_wins_vs_gather"] = int((tail[:, 2] < tail[:, 1]).sum())
    result["fused_wins_vs_native"] = int((tail[:, 2] < tail[:, 0]).sum())
    return result


def device(x):
    if x.dtype == np.uint16:
        return torch.from_numpy(x.view(np.int16)).view(torch.bfloat16).to("npu")
    return torch.from_numpy(x).to("npu")


def host(x):
    x = x.cpu()
    if x.dtype == torch.bfloat16:
        return x.view(torch.int16).numpy().view(np.uint16)
    return x.numpy()


def all_ranks(x, world):
    out = x.new_empty((world*x.shape[0], *x.shape[1:]))
    gather(out, x)
    return host(out).reshape(world, *x.shape)


class Layer:
    def __init__(self, args, n, rank, world, seed):
        self.world = world
        self.n = n
        self.parts = [np.stack([ffn(n, r, args.layout, seed, flip)[1] for r in range(world)])
                      for flip in (False, True)]
        self.gold = [rank_sum(x) for x in self.parts]
        self.inputs = roll_inputs(n, seed)
        self.fixed = {i: device(x) for i, x in self.inputs.items()}
        src, _ = ffn(n, rank, args.layout, seed)
        self.src = [device(x) for x in src]
        self.shared = [self.src[-1].clone(), -self.src[-1]]
        self.buffers = {}
        self.kernels = {}
        for i, method in enumerate(METHODS):
            local = torch.empty((n, H), dtype=torch.bfloat16, device="npu")
            stack = local.new_empty((world*n, H)) if method != "native" else None
            outputs = {k: device(x) for k, x in roll_buffers(n, 13 + 17*i).items()}
            self.buffers[method] = local, stack, outputs
            produce = producer(args.build, n, args.layout, [x.data_ptr() for x in self.src], local.data_ptr())
            x = stack if method == "fused" else local
            ptrs = {k: v.data_ptr() for k, v in {**self.fixed, **outputs, 0: x}.items()}
            project = consumer(args.build, n, world if method == "fused" else 1, ptrs)
            self.kernels[method] = produce, project

    def select(self, flip):
        self.src[-1].copy_(self.shared[flip])

    def run(self, method, stream):
        local, stack, _ = self.buffers[method]
        produce, project = self.kernels[method]
        produce(stream)
        if method == "native":
            dist.all_reduce(local)
        else:
            gather(stack, local)
            if method == "gather":
                combine(stack, local, self.world)
        project(stream)

    def check(self, flip, rank, digest, full):
        ref, stack, reference = self.buffers["gather"]
        local, fused_stack, candidate = self.buffers["fused"]
        expected = self.parts[flip]
        equal("FFN 收尾", expected[rank], host(local))
        for x in (stack, fused_stack):
            equal("AllGather", expected, host(x).reshape(expected.shape))
        equal("固定顺序求和", self.gold[flip], host(ref))
        a, b = ({i: host(out[i]) for i in OUTPUTS} for out in (reference, candidate))
        if full:
            verify(self.inputs, a, b)
        else:
            for i in OUTPUTS:
                equal(f"输出 {i}", a[i], b[i])
        for i in OUTPUTS:
            digest.update(a[i].tobytes())
        # 原生 BF16 归约的顺序可能不同，单列其差异数量。
        native = host(self.buffers["native"][0])
        return int(np.count_nonzero(native != self.gold[flip]))


def measure(args, rank, world, stream):
    layers = [Layer(args, args.tokens, rank, world, args.seed+i) for i in range(args.layers)]
    graphs = {}
    fingerprints = {}
    native_diffs = []

    def select(flip):
        for layer in layers:
            layer.select(flip)

    def run(method):
        for layer in layers:
            layer.run(method, stream.npu_stream)

    def validate(flip):
        stream.synchronize()
        digest = hashlib.sha256()
        diff = sum(layer.check(flip, rank, digest, flip not in fingerprints) for layer in layers)
        value = np.frombuffer(digest.digest(), dtype=np.uint8).astype(np.int32)
        rows = all_ranks(device(np.append(value, np.int32(diff))), world)
        if not (rows[:, :-1] == value).all() or fingerprints.setdefault(flip, digest.digest()) != digest.digest():
            raise ValueError("跨 rank 或跨重放的输出不同")
        native_diffs.append(rows[:, -1].tolist())

    for i in range(3):
        select(i % 2)
        for method in METHODS:
            run(method)
        validate(i % 2)
    for method in METHODS:
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            run(method)
        stream.synchronize()
        graphs[method] = graph
    for i in range(6):
        select(i % 2)
        for method in METHODS:
            graphs[method].replay()
        validate(i % 2)

    rng = random.Random(args.seed)
    events = []
    for i in range(-8, args.repeats):
        select(i % 2)
        pair = {}
        for method in rng.sample(METHODS, len(METHODS)):
            start = torch.npu.Event(enable_timing=True)
            stop = torch.npu.Event(enable_timing=True)
            start.record()
            graphs[method].replay()
            stop.record()
            pair[method] = start, stop
        events.append(pair)
    validate((args.repeats - 1) % 2)
    times = np.array([[pair[m][0].elapsed_time(pair[m][1]) * 1000 / args.layers
                       for m in METHODS] for pair in events[8:]], dtype=np.float32)
    result = summary(all_ranks(device(times), world))
    return dict(synthetic=True, device=torch.npu.get_device_name(rank), world=world,
                tokens=args.tokens, layout=args.layout, layers=args.layers, repeats=args.repeats,
                seed=args.seed, outputs=len(OUTPUTS), verified_passes=len(native_diffs),
                gather_fused_different=0, native_sum_different=native_diffs,
                hccl={k: os.environ.get(k) for k in ("HCCL_OP_EXPANSION_MODE", "HCCL_DETERMINISTIC")},
                timing=result)


def main():
    global torch, dist, gather, combine
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--build", type=Path, default=DEFAULT)
    p.add_argument("--layout", choices=("ep", "tp"), required=True)
    p.add_argument("--tokens", type=int, choices=(5, 6), required=True)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--repeats", type=int, default=48)
    p.add_argument("--seed", type=int, default=777)
    args = p.parse_args()
    world = int(os.environ.get("WORLD_SIZE", 0))
    if world not in (2, 8) or int(os.environ.get("LOCAL_WORLD_SIZE", 0)) != world:
        p.error("用 torchrun 在单机上启动 2 或 8 个进程")
    if not 1 <= args.layers <= 40 or not 4 <= args.repeats <= 512 or args.seed < 0:
        p.error("要求 1 到 40 层、4 到 512 轮和非负种子")
    # 这里直接在当前流提交 C ABI 调用，避免排在异步主机队列中尚未下发的操作之前。
    os.environ["TASK_QUEUE_ENABLE"] = "0"
    import torch
    import torch_npu  # noqa: F401
    import torch.distributed as dist
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "runner"))
    from ranksum910 import combine
    gather = dist.all_gather_single if hasattr(dist, "all_gather_single") else dist.all_gather_into_tensor
    rank = int(os.environ["LOCAL_RANK"])
    torch.set_num_threads(1)
    torch.npu.set_device(rank)
    dist.init_process_group("hccl", timeout=timedelta(minutes=10))
    try:
        if rank != dist.get_rank() or world != dist.get_world_size():
            raise RuntimeError("通信组不匹配")
        stream = torch.npu.Stream()
        with torch.inference_mode(), torch.npu.stream(stream):
            result = measure(args, rank, world, stream)
        if rank == 0:
            print("BOUNDARY_RESULT", json.dumps(result, allow_nan=False), flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
