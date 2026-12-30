"""Compare three-launch EP8 against wave schedules on one 24-Cube 910C."""
import argparse
import ctypes as c
import json
import os
from pathlib import Path
import random
from statistics import median

import torch
import torch_npu  # noqa: F401


def load(path, timed):
    symbol = "launch_wave_ticks" if timed else "launch_wave"
    fn = getattr(c.CDLL(str(path.resolve(strict=True))), symbol)
    fn.argtypes = [c.c_void_p] * (15 + int(timed)) + [c.c_uint32, c.c_int]
    fn.restype = None
    return fn


def routing(rng, count, first):
    # Distinct local IDs per token, repeated local experts across tokens.
    experts = rng.sample(range(48), count)
    ids = [None] * 36
    for slot, expert in zip(rng.sample(range(36), count), experts):
        ids[slot] = expert
    words = [0] * 12
    for token in range(6):
        pos = 6 * token
        row = ids[pos:pos + 6]
        if count and None in row and rng.random() < 0.65:
            available = [e for e in experts if e not in row]
            if available:
                ids[pos + row.index(None)] = rng.choice(available)
        for expert in ids[pos:pos + 6]:
            if expert is not None:
                words[2 * token + expert // 32] |= 1 << (expert % 32)
    remote = (first + 48) % 384
    data = [first + e if e is not None else remote + i for i, e in enumerate(ids)]
    return torch.tensor(data + words, dtype=torch.int64).int().npu()


def outputs():
    return [torch.zeros(shape, dtype=t, device="npu") for shape, t in [
        ((36,), torch.int32), ((36, 2304), torch.int8), ((36,), torch.float32),
        ((36,), torch.int32), ((72, 5120), torch.float16)]]


def main(args):
    if not __debug__ or os.getenv("TASK_QUEUE_ENABLE") != "0" or torch.npu.device_count() != 1:
        raise RuntimeError("Expected one visible device, assertions and TASK_QUEUE_ENABLE=0")
    torch.npu.set_device(0)
    if torch.npu.get_device_limit(0)["cube_core_num"] != 24 or "910_93" not in torch.npu.get_device_name(0):
        raise RuntimeError("Expected a 24-Cube 910C")
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    stream = torch.npu.Stream()
    torch.npu.set_stream(stream)
    launch = load(args.lib / "waves.so", False)
    trace = load(args.lib / "ticks.so", True)
    stamps = torch.zeros((72, 16), device="npu", dtype=torch.int64)

    def rand(*shape):
        return torch.randint(-127, 128, shape, dtype=torch.int8, device="npu")

    def scale(n):
        return torch.full((48, n), 2.0**-15, dtype=torch.float32, device="npu").view(torch.int32).long()

    x = rand(12, 2560)
    w, sw = rand(48, 72, 5120, 32), scale(4608)
    dw, ds = rand(48, 80, 2304, 32), scale(5120)
    bias = torch.randn((48, 4608), device="npu")
    sx = torch.rand((6,), device="npu").add_(0.1)
    raw = torch.empty((48, 12, 4608), device="npu", dtype=torch.float16)
    first = args.rank * 48
    ref, test = outputs(), outputs()

    def params(labels, buffers):
        info, mid, ts, idx, dy = buffers
        tensors = (x, labels, w, sw, raw, info, bias, sx, mid, ts, idx, dw, ds, dy)
        return [stream.npu_stream, *(t.data_ptr() for t in tensors)]

    labels = routing(rng, 6, first)
    expected, actual = params(labels, ref), params(labels, test)
    captured = []
    for mode in range(6):
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            launch(*actual, first, mode)
        captured.append(graph)

    def compare(mode, n):
        stream.synchronize()
        for i, (a, b) in enumerate(zip(ref, test)):
            assert torch.equal(a.cpu().view(torch.uint8), b.cpu().view(torch.uint8)), (mode, n, i)

    for n in [0, 36, 1, 16, 2, 7, 8, 3, 5, 0, 4, 12] + list(range(37)):
        labels.copy_(routing(rng, n, first))
        x.random_(-127, 128)
        for t in ref:
            t.zero_()
        launch(*expected, first, 0)
        for mode, graph in enumerate(captured):
            raw.fill_(-2)
            for t in test:
                t.zero_()
            graph.replay()
            compare(mode, n)
    print("Bitwise replay OK", args.seed, flush=True)
    result = dict(seed=args.seed, rank=args.rank, timings={}, ticks={})
    for n in args.counts:
        labels.copy_(routing(rng, n, first))
        for t in ref:
            t.zero_()
        launch(*expected, first, 0)
        marks = {}
        for mode in range(1, 6):
            samples = []
            for _ in range(8):
                stamps.zero_()
                raw.fill_(-2)
                for t in test:
                    t.zero_()
                trace(*actual, stamps.data_ptr(), first, mode)
                compare(mode, n)
                rows = stamps.cpu()[:, :8].tolist()
                if not any(any(row) for row in rows[60:]):
                    rows = rows[:60]
                grid = len(rows) // 3
                assert result.setdefault("grid", grid) == grid
                origin = min(row[0] for row in rows)
                assert origin > 0
                for lane, row in enumerate(rows):
                    valid = [t for i, t in enumerate(row) if not (lane < grid and mode == 1 and i in (4, 5))]
                    assert all(valid) and sorted(valid) == valid, (lane, row)
                samples.append([[t - origin if t else None for t in row] for row in rows])
            marks[mode] = samples
        result["ticks"][n] = marks

        # Retain all label storage across graph replay. Each graph sees the same 25 masks.
        batch = [routing(rng, n, first) for _ in range(25)]
        graphs = []
        for mode in range(6):
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph, stream=stream):
                for item in batch:
                    launch(*params(item, test), first, mode)
            graphs.append(graph)
        data = [[] for _ in graphs]
        for rep in range(22):
            order = list(range(len(graphs)))
            rng.shuffle(order)
            pairs = [[] for _ in graphs]
            for mode in order + order[::-1]:
                start, end = [torch.npu.Event(enable_timing=True) for _ in range(2)]
                start.record()
                graphs[mode].replay()
                end.record()
                pairs[mode].append((start, end))
            stream.synchronize()
            if rep >= 2:
                for mode, events in enumerate(pairs):
                    data[mode].append(sum(a.elapsed_time(b) for a, b in events) * 500 / len(batch))
        result["timings"][n] = data
        print("Experts", n, "median us", [round(median(v), 3) for v in data], flush=True)
    with args.result.open("x") as file:
        json.dump(result, file, allow_nan=False)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--lib", type=Path, default=Path(__file__).parent / "build")
    cli.add_argument("--seed", type=int, default=560)
    cli.add_argument("--rank", type=int, choices=range(8), default=3)
    cli.add_argument("--counts", type=int, nargs="+", choices=range(37), default=[8, 4, 6, 10, 2])
    cli.add_argument("--result", type=Path, required=True)
    main(cli.parse_args())
