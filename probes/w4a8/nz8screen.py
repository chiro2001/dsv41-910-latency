"""A3, queued T6 graph. Compare unchanged ModelSlim NZ layout with native W4A8."""
from pathlib import Path
import json
import os
import random
import statistics as st
import sys

import numpy as np
import torch
import torch_npu  # noqa: F401

from nzcheck import load_custom, scenario, native, padded_down


def routed(up, down, x, ids, p, modes):
    ops = torch.ops.lxr_nz8
    mid, sm = ops.up(x, ids, *up, *modes[:2])
    raw = ops.down(mid, ids, *down[:2], modes[2])
    return ops.combine(raw, down[2], sm, ids, p)


def load():
    assert __debug__ and os.environ.get('TASK_QUEUE_ENABLE') == '1'
    torch.npu.set_device(0)
    torch.npu.config.allow_internal_format = True
    load_custom()
    path = os.getenv('NZ8_OP', str(Path(__file__).resolve().with_name('nz8_op.so')))
    torch.ops.load_library(path)


@torch.inference_mode()
def check(stream, modes, seed, count, layers=40, banks=3):
    rng = random.Random(seed)
    gen = torch.Generator(device='npu').manual_seed(seed)
    tags = np.load('routes.npz')['target128'][:count, :layers].astype(np.int32)
    assert tags.min() >= 0 and tags.max() < 384
    labels = torch.tensor(tags, device='npu').view(count, layers, 6, 6)
    # Match per-layer allocator alignment for the two top-k buffers.
    ids = torch.empty(layers, 40, device='npu', dtype=torch.int32)[:, :36].view(layers, 6, 6)
    x = torch.empty(layers, 6, 5120, device='npu', dtype=torch.bfloat16)
    p = torch.empty(layers, 40, device='npu')[:, :36].view(layers, 6, 6)
    def change(j):
        x.normal_(generator=gen)
        p.uniform_(generator=gen)
        p.div_(p.sum(-1, keepdim=True))
        ids.copy_(labels[j])
    change(0)
    shards = []
    for j in range(banks):
        up, down, *_ = scenario(6, 384, 6, seed + j)
        shards.append((up, down, padded_down(down)))
    def run(k, modes):
        out = []
        for i in range(layers):
            up, down, pad = shards[i % banks]
            if k == 0:
                v = native(up, pad, x[i], ids[i], p[i])[0]
            else:
                v = routed(up, pad if k == 320 else down, x[i], ids[i], p[i], modes)
            out.append(v)
        return out
    def match(y, ref, ix):
        actual = torch.stack(y).cpu()
        if not torch.equal(actual, ref):
            neq = actual != ref
            idx = tuple(torch.nonzero(neq)[0].tolist())
            raise RuntimeError((ix, int(neq.sum()), float((actual.float()-ref.float()).abs().max()),
                                idx, actual[idx].item(), ref[idx].item()))
    graphs = {}
    for k, mode in modes:
        print('capture', k, mode, flush=True)
        values = run(k, mode)
        stream.synchronize()
        if k == 0: ref = torch.stack(values).cpu()
        else: match(values, ref, (k, mode))
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            y = run(k, mode)
        graphs[k, mode] = graph, y
    order = list(graphs)
    times = {key: [] for key in order}
    checked = 0
    for j in range(-5, count):
        change(j)
        rng.shuffle(order)
        events = {}
        for key in order:
            a, b = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
            a.record()
            graphs[key][0].replay()
            b.record()
            events[key] = a, b
        stream.synchronize()
        if j >= 0:
            for key, (a, b) in events.items():
                times[key].append(round(a.elapsed_time(b) * 1000 / layers, 6))
            if len(modes) <= 6 or j in {0, count//4, count//2, count*3//4, count-1}:
                ref = torch.stack(graphs[0, ()][1]).cpu()
                assert torch.isfinite(ref).all()
                for key in order:
                    if key[0]:
                        match(graphs[key][1], ref, (j, key))
                checked += ref.numel()
                if j % 8 == 0 or j == count - 1:
                    print('replay', j, checked, flush=True)
    for (k, mode), v in times.items():
        print(json.dumps(dict(k=k, mode=mode, seed=seed, layers=layers, banks=banks, checked=checked,
                              median=st.median(v), mean=st.mean(v), p95=sorted(v)[int(.95*count)], us=v)),
              flush=True)


if __name__ == '__main__':
    load()
    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        trial = sys.argv[1] if len(sys.argv) > 1 else 'up'
        if trial == 'up':
            variants = [(320, (0, i, 0)) for i in range(32)]
            check(stream, [(0, ()), (288, (0, 2, 0)), *variants], 4282, 32)
        elif trial == 'down':
            i = int(sys.argv[2])
            variants = [(k, (0, i, j)) for k in (288, 320) for j in range(16)]
            check(stream, [(0, ()), *variants], 7821, 32)
        elif trial == 'confirm':
            i, a, b = map(int, sys.argv[2:5])
            for seed in (381, 536):
                variants = [(k, (q, i, j)) for k, j in [(288, a), (320, b)] for q in (0, 1)]
                check(stream, [(0, ()), *(variants if seed == 381 else reversed(variants))], seed, 96)
        else:
            raise ValueError(trial)
