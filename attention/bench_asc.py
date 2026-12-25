"""Paired TP2 Wo_A and Wo_A -> Wo_B BF16 checks with one NPU, no collectives."""
from __future__ import annotations

import argparse
import gc
import statistics
import torch

from bench_projection import emit, prepare
from bench_attention import capture
from asc910 import AscTile


def equal(y, ref):
    a = y.contiguous().view(torch.int16)
    b = ref.contiguous().view(torch.int16)
    n = int(torch.count_nonzero(a != b))
    if n:
        err = float((ref.float() - y.float()).abs().amax())
        raise AssertionError(f"{n}/{ref.numel()} different BF16 bit patterns, max absolute error {err}")
    return ref.numel()


def dynamic(spec, rows, device):
    """Check eager, graph and the stream boundaries before benchmarking."""
    w = torch.randn((4, 4096, 1024), device=device, dtype=torch.bfloat16)
    tile = AscTile.parse(spec)
    packed = tile.pack(w)
    equal(tile.unpack(packed), w)
    pre = torch.randn((128, 4, 4096), device=device, dtype=w.dtype)
    native = prepare("A", "native", [w])
    fallback = prepare("A", "native", [tile.unpack(packed)])
    equal(fallback(0, pre), native(0, pre))
    for t in rows:
        x = torch.randn((t, 4, 4096), device=device, dtype=w.dtype)
        d = torch.randn_like(x)
        b = torch.randn((t, 4, 1024), device=device, dtype=w.dtype)
        def invoke():
            return tile.run(x + d, packed, 1024) + b
        def ref():
            return native(0, x + d) + b
        total = equal(invoke(), ref())
        graph, y = capture(invoke)
        total += equal(y, ref())
        for i in range(6):
            x.normal_()
            x.mul_(2 ** (i - 3))
            b.normal_()
            graph.replay()
            total += equal(y, ref())
        emit(stage="stream", spec=spec, rows=t, neq=0, total=total, status="ok")
        del y, graph


def timing(ref, test, count, rounds, replays):
    for g in (ref, test, test, ref):
        g.replay()
    torch.npu.synchronize()
    results = [[], []]
    pairs = []
    for i in range(rounds):
        for j in (i % 2, 1 - i % 2):
            t0 = torch.npu.Event(enable_timing=True)
            t1 = torch.npu.Event(enable_timing=True)
            g = (ref, test)[j]
            t0.record()
            for _ in range(replays):
                g.replay()
            t1.record()
            pairs.append((j, t0, t1))
    torch.npu.synchronize()
    for j, a, b in pairs:
        results[j].append(round(a.elapsed_time(b) * 1000 / (replays * count), 4))
    med = statistics.median
    delta = [round(a - b, 4) for a, b in zip(*results)]
    return dict(reference_us=med(results[0]), test_us=med(results[1]),
                saved_us=med(delta), reference_samples=results[0], samples=results[1])


def one_row(args, rows, stage, specs, baseline):
    c = args.weights
    device = args.device

    def rand(*size):
        return torch.randn(size, device=device, dtype=torch.bfloat16)
    wa = [rand(4, 4096, 1024) for _ in range(c)] if "A" in stage else []
    wb = [rand(5120, 4096) for _ in range(c)] if "B" in stage else []
    batches = [[rand(rows, 4, 4096) if "A" in stage else rand(rows, 4096)
                for _ in range(c)] for _ in range(args.draws)]

    def make(spec):
        if stage == "AB":
            a, b = spec.split("+")
            run_a = prepare("A", a, wa)
            run_b = prepare("B", b, wb)
            def both(i, x):
                return run_b(i, run_a(i, x).view(rows, -1))
            return both
        return prepare(stage, spec, wa if stage == "A" else wb)

    def graph_for(run):
        def chain():
            return tuple(run(i, x) for i, x in enumerate(batches[0]))
        return capture(chain)

    ref_fn = make("native+native" if stage == "AB" else "native")
    refs = [torch.stack([ref_fn(i, x) for i, x in enumerate(batch)]) for batch in batches]
    old = make(baseline)
    reference, initial = graph_for(old)
    equal(torch.stack(initial), refs[0])
    for spec in specs:
        run = make(spec)
        total = 0
        for batch, y0 in zip(batches, refs):
            values = torch.stack([run(i, x) for i, x in enumerate(batch)])
            total += equal(values, y0)
        graph, replayed = graph_for(run)
        equal(torch.stack(replayed), refs[0])
        stats = timing(reference, graph, c, args.rounds, args.replays)
        equal(torch.stack(replayed), refs[0])
        emit(stage=stage, baseline=baseline, spec=spec, rows=rows, weights=c,
             total=total, neq=0, status="ok", **stats)
        del graph, replayed, run
    del reference, initial, old
    gc.collect()


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="npu:0")
    p.add_argument("--rows", default="6,5,4")
    p.add_argument("--stream", default="asc:256x4")
    p.add_argument("--a", default="native,asc:256x4,asc:256x4x1,asc:128x4,asc:128x8,asc:256x2,asc:512x2,asc:256x4x0x1")
    p.add_argument("--b", default="nz,nz_mm")
    p.add_argument("--pairs", default="")
    p.add_argument("--base-a", default="split:6x256x1")
    p.add_argument("--base-b", default="native")
    p.add_argument("--weights", type=int, default=40)
    p.add_argument("--draws", type=int, default=2)
    p.add_argument("--rounds", type=int, default=10)
    p.add_argument("--replays", type=int, default=6)
    p.add_argument("--seed", type=int, default=1214)
    args = p.parse_args()
    rows = list(map(int, args.rows.split(",")))
    assert set(rows).issubset({4, 5, 6}) and args.rounds % 2 == 0
    torch.set_num_threads(2)
    torch.npu.set_device(args.device)
    torch.npu.config.allow_internal_format = True
    torch.manual_seed(args.seed)
    emit(stage="config", **vars(args))
    if args.stream:
        for spec in args.stream.split(","):
            dynamic(spec, rows, args.device)
    for t in rows:
        for stage, choices, base in (
                ("A", args.a, args.base_a),
                ("B", args.b, args.base_b),
                ("AB", args.pairs, args.base_a + "+" + args.base_b)):
            if choices:
                one_row(args, t, stage, choices.split(","), base)
    torch.npu.synchronize()
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
