"""Synthetic BS1 T6 slot/plan submission study. No model, process group, or profiler."""
import argparse
import json
import math
import os
from pathlib import Path
import random
from statistics import mean, median
import sys
import time

import torch
import torch_npu  # noqa: F401
import triton
import triton.language as tl

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "runner"))
from meta910 import _plan_lookup
from slot910 import _slot_pair

SLOTS = 13
PLANS = 5
CAP = 8192
LENGTHS = (6, 7, 127, 128, 129, 2048, 2049, 8192)


@triton.jit
def _joined(src, xy, flat, table, out, seq, flags,
            COUNT: tl.constexpr, STRIDE: tl.constexpr):
    i = tl.program_id(0)
    n = tl.load(seq)
    if i < COUNT:
        j = tl.arange(0, 8)
        c2 = tl.load(flags + i)
        v = tl.load(src + i * 8 + j, j < 6, other=-1)
        good = (v >= 0) & ((c2 == 0) | (((v & 1) == 1) & (((n - 6 + j) & 1) == 1)))
        x = tl.where(c2 == 1, v // 2, v)
        b = tl.where(c2 == 1, 64, 128)
        z = xy + i * 16 + 2 * j
        tl.store(z, tl.where(good, x // b, -1), j < 6)
        tl.store(z + 1, tl.where(good, x % b, -1), j < 6)
        tl.store(flat + i * 8 + j, tl.where(good, x, -1), j < 6)
    else:
        k = tl.arange(0, 1024)
        p = i - COUNT
        tl.store(out + p * 1024 + k, tl.load(table + p * STRIDE + n * 1024 + k))


def summary(values):
    return {key: round(stat, 3) for key, stat in (
        ("mean", mean(values)), ("p50", median(values)),
        ("p95", sorted(values)[math.ceil(.95*len(values))-1]))}


def run(samples, batch):
    torch.npu.set_device(0)
    stream = torch.npu.Stream()
    torch.npu.set_stream(stream)
    flags = [int(i % 3 == 1) for i in range(SLOTS)]
    c2 = torch.tensor(flags, dtype=torch.int32, device='npu')
    rng = torch.Generator().manual_seed(102)
    cpu = torch.randint(0, 2**24, (PLANS, CAP+1, 1024), generator=rng, dtype=torch.int32)
    table = cpu.to('npu')
    src = torch.empty((SLOTS, 8), device='npu', dtype=torch.int64)
    xy = torch.empty((SLOTS, 8, 2), device='npu', dtype=torch.int32)
    flat = torch.empty_like(src)
    out = torch.empty((PLANS, 1024), dtype=torch.int32, device='npu')
    seq = torch.empty((1,), dtype=torch.int32, device='npu')
    half, residual = torch.empty_like(seq), torch.empty_like(seq)
    pos = torch.empty((8,), dtype=torch.int64, device='npu')
    cu = torch.tensor([0, 6], dtype=torch.int32, device='npu')
    inputs = {}
    for n in LENGTHS:
        v = torch.randint(0, 16384, src.shape, dtype=torch.int64, generator=rng)
        v[0, :6] = torch.tensor([-1, 0, 127, 128, 129, 255])
        v[1, :6] = torch.tensor([127, 127, 129, 129, -1, -1])
        inputs[n] = (v, v.to('npu'), (torch.arange(8) + n-6).to('npu'))

    def fill(n):
        _, v, p = inputs[n]
        src.copy_(v)
        pos.copy_(p)
        seq.fill_(n)
        half.fill_(n//2)
        residual.fill_(n%2)
        for buf in (xy, flat, out):
            buf.fill_(-777)

    # Stage all views outside the measured region. Matched counts, synthetic C2 mix.
    slots = [(src[i], pos, cu, xy[i], flat[i], 6, 64 if f else 128,
              1, 2, 1, 6, 1, bool(f), True) for i, f in enumerate(flags)]
    plans = [(table[i], out[i], half if i%2 else seq, residual, CAP, bool(i%2))
             for i in range(PLANS)]
    launch = _slot_pair[(1,)]
    lookup = _plan_lookup[(1,)]
    fused = _joined[(SLOTS+PLANS,)]

    def split():
        for args in slots:
            launch(*args)
        for args in plans:
            lookup(*args)

    def joined():
        fused(src, xy, flat, table, out, seq, c2, SLOTS, (CAP+1)*1024)

    paths = {"split": split, "joined": joined}
    graphs = []
    fill(128)
    for key, call in list(paths.items()):
        for _ in range(4):
            call()
        stream.synchronize()
        g = torch.npu.NPUGraph()
        with torch.npu.graph(g, stream=stream):
            call()
        g.replay()
        stream.synchronize()
        graphs.append(g)
        paths[key+"_graph"] = g.replay

    checked = 0
    for n in LENGTHS:
        v = inputs[n][0]
        expect_xy = torch.full(xy.shape, -777, dtype=torch.int32)
        expect_flat = torch.full(flat.shape, -777, dtype=torch.int64)
        for i, f in enumerate(flags):
            for j in range(6):
                a = int(v[i, j])
                valid = a >= 0 and (not f or a % 2 == (n-6+j) % 2 == 1)
                x = a // (1+f) if valid else -1
                expect_flat[i, j] = x
                expect_xy[i, j] = torch.tensor(divmod(x, 128//(1+f)) if valid else (-1, -1))
        for key, call in paths.items():
            fill(n)
            call()
            for name, a, b in (("xy", xy, expect_xy), ("flat", flat, expect_flat),
                               ("plans", out, cpu[:, n])):
                if not torch.equal(a.cpu(), b):
                    raise RuntimeError((key, n, name))
                checked += b.numel()

    begin, end = [torch.npu.Event(enable_timing=True) for _ in range(2)]
    rows = {k: [] for k in paths}
    order = list(paths)
    shuffle = random.Random(102)
    for i in range(-4, samples):
        shuffle.shuffle(order)
        for key in order:
            fill(LENGTHS[i % len(LENGTHS)])
            stream.synchronize()
            call = paths[key]
            begin.record()
            t0 = time.perf_counter_ns()
            c0 = time.thread_time_ns()
            for _ in range(batch):
                call()
            c1 = time.thread_time_ns()
            t1 = time.perf_counter_ns()
            end.record()
            stream.synchronize()
            t2 = time.perf_counter_ns()
            device = begin.elapsed_time(end)*1e3/batch
            if i >= 0:
                rows[key].append(((t1-t0)/1e3/batch, (c1-c0)/1e3/batch,
                                  device, (t2-t0)/1e3/batch))
    names = ('submit_wall_us', 'thread_cpu_us', 'event_span_us', 'through_sync_us')
    report = {k: dict(zip(names, map(summary, zip(*v)))) for k, v in rows.items()}
    for k in rows:
        report[k]['sync_wins_vs_split'] = sum(a[-1] < b[-1] for a, b in zip(rows[k], rows['split']))
    return dict(samples=samples, batch=batch, slots=SLOTS, plans=PLANS,
                queue=os.getenv('TASK_QUEUE_ENABLE','inherit'), checked=checked,
                reports=report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--samples', type=int, choices=(16, 32, 64, 128), default=64)
    parser.add_argument('--batch', type=int, choices=(1, 8, 32), default=1)
    args = parser.parse_args()
    print('SLOT_REPLAY', json.dumps(run(args.samples, args.batch), allow_nan=False))
