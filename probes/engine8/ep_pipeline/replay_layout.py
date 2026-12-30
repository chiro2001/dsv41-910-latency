"""Replay the synthetic worst-owner local work. No IPC, routing, reduction or accuracy claim."""
import json
from statistics import mean, median

import numpy as np


def validate(inputs):
    if set(inputs) != {"0", "2", "3", "8"}:
        raise ValueError("Expected a layout.py output")
    shape = inputs["0"].shape
    if len(shape) != 3 or shape[0] < 1 or shape[1:] != (40, 48):
        raise ValueError("Expected [steps, 40, 48]")
    for x in inputs.values():
        if x.dtype != np.int32 or x.shape != shape:
            raise ValueError("Route shape or dtype")
        ids = x[..., :36].reshape(-1, 6, 6)
        if ids.min() < 0 or ids.max() >= 384 or (np.diff(np.sort(ids), axis=-1) == 0).any():
            raise ValueError("Invalid Top6 row")
        masks = x[..., 36:].reshape(-1, 6, 2).astype(np.uint32).astype(np.uint64)
        bits = np.where(ids < 48, np.uint64(1) << (ids.astype(np.uint64) % 64), 0)
        if not np.array_equal(np.bitwise_or.reduce(bits, axis=-1), masks[..., 0] | masks[..., 1] << 32):
            raise ValueError("Bitmap does not describe local expert IDs")


def replay(args, rng, stream, node, shared, params, issue, separate, ref, test):
    import torch
    if args.layers != 40 or args.rank != 0:
        raise ValueError("Layout replay expects --layers 40 --rank 0")
    with np.load(args.layout, allow_pickle=False) as buf:
        validate(buf)
        tables = {int(c): torch.from_numpy(buf[c]).npu() for c in buf.files}
    modes = [0, 2, 4]
    nodes = [node() for _ in range(args.layers)]
    for _ in range(3):
        shared(nodes[0], True)
    batch = tables[0][0].clone()
    graphs, outs = [], []
    for mode in modes:
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            z = [issue(mode, t, params(batch[j], test, j), True) for j, t in enumerate(nodes)]
        graphs.append(graph)
        outs.append(z)

    def check():
        for val in ref:
            val.zero_()
        separate(*params(batch[-1], ref), 0, 0)
        expected = shared(nodes[-1], True)
        length = (batch[-1, :36].cpu() < 48).sum().item()
        for m, graph, z in zip(modes, graphs, outs, strict=True):
            for val in test:
                val.zero_()
            graph.replay()
            stream.synchronize()
            assert torch.equal(z[-1].cpu(), expected.cpu())
            for i, (a, b) in enumerate(zip(ref, test, strict=True)):
                if i in (1, 2, 4):
                    size = length*(2 if i == 4 else 1)
                    a, b = a[:size], b[:size]
                assert torch.equal(a.cpu().view(torch.uint8), b.cpu().view(torch.uint8)), (m, i)

    for table in tables.values():
        for j in [0, len(table)-1]:
            batch.copy_(table[j])
            check()
    result = dict(modes=modes, seed=args.seed, timings={c: [[] for _ in modes] for c in tables})
    for j in range(len(tables[0])):
        caps = list(tables)
        rng.shuffle(caps)
        for cap in caps:
            batch.copy_(tables[cap][j])
            for graph in graphs:
                graph.replay()
            stream.synchronize()
            events = [[] for _ in modes]
            for _ in range(3):
                order = list(range(len(modes)))
                rng.shuffle(order)
                for m in order + order[::-1]:
                    a, b = (torch.npu.Event(enable_timing=True) for _ in range(2))
                    a.record()
                    graphs[m].replay()
                    b.record()
                    events[m].append((a, b))
            stream.synchronize()
            for k, ev in enumerate(events):
                result["timings"][cap][k].append(median(a.elapsed_time(b) for a, b in ev))
    for cap, t in result["timings"].items():
        print("copies", cap, "40-layer milliseconds", [round(mean(x), 4) for x in t])
    with args.result.open("x") as result_file:
        json.dump(result, result_file, allow_nan=False)
