"""Per-shard BF16 Wo_A and Wo_B tests on one Ascend DIE.

Use --cpu for layout checks without torch_npu. No TP collective is performed.
The two captured graphs run in alternating order, equally often first and last.
"""
from __future__ import annotations

import argparse
import json
import statistics

import torch

from tiles910 import A_SPECS, B_SPECS, Tile, verify_cpu


def emit(**row):
    print(json.dumps(row, sort_keys=True), flush=True)


def prepare(stage, spec, weights):
    import torch_npu

    if spec in ("native", "nz", "nz_mm"):
        if spec != "native":
            def convert(w):
                if w.ndim == 3:
                    w = torch.empty(tuple(w.shape), device=w.device, dtype=w.dtype).copy_(w)
                return torch_npu.npu_format_cast(w, 29)

            weights = [convert(w) for w in weights]
            if any(int(torch_npu.get_npu_format(w)) != 29 for w in weights):
                raise RuntimeError("Format 29 not active")
        if stage == "A":
            def one(x, w):
                return torch_npu.npu_transpose_batchmatmul(
                    x, w, perm_x1=(1, 0, 2), perm_x2=(0, 1, 2),
                    perm_y=(1, 0, 2), batch_split_factor=1)
        elif spec == "nz_mm":
            def one(x, w):
                return torch.mm(x, w.t())
        else:
            def one(x, w):
                return torch.nn.functional.linear(x, w)
    else:
        tile = Tile.parse(spec)
        if stage == "A":
            weights = [tile.pack(w) for w in weights]

            def one(x, w):
                return tile.run(x, w, 1024)
        else:
            weights = [tile.pack(w.t().unsqueeze(0)) for w in weights]

            def one(x, w):
                return tile.run(x.unsqueeze(1), w, 5120)[:, 0]

    def run(i, x):
        return one(x, weights[i])

    return run


def make_chain(fn, inputs):
    def chain():
        for i, x in enumerate(inputs):
            y = fn(i, x)
        return y
    return chain


def paired(a, b, ncalls, *, replays=6, rounds=8):
    times = [[], []]
    events = []
    for g in (a, b, b, a):
        g.replay()
    torch.npu.synchronize()
    for i in range(rounds):
        for j in (i % 2, 1 - i % 2):
            start = torch.npu.Event(enable_timing=True)
            end = torch.npu.Event(enable_timing=True)
            g = (a, b)[j]
            start.record()
            for _ in range(replays):
                g.replay()
            end.record()
            events.append((j, start, end))
    torch.npu.synchronize()
    for j, start, end in events:
        times[j].append(start.elapsed_time(end) * 1000 / (ncalls * replays))
    med = statistics.median
    return {"native_us": round(med(times[0]), 4), "test_us": round(med(times[1]), 4),
            "saved_us": round(med([x - y for x, y in zip(*times)]), 4)}


def check(refs, ys):
    a = torch.cat(refs)
    b = torch.cat(ys)
    assert a.shape == b.shape and b.dtype == torch.bfloat16
    n = (a != b).sum().item()
    rel = ((a.float() - b.float()).norm() / a.float().norm().clamp_min(1e-20)).item()
    if not torch.isfinite(b).all().item() or not rel < 0.01:
        raise AssertionError((n, rel))
    return {"neq": n, "total": a.numel(), "rel": rel}


def run_stage(args, stage, rows, specs):
    from bench_attention import capture

    d, g, count = args.device, 8 // args.tp, args.weights
    ws = (g, 4096, 1024) if stage == "A" else (5120, g * 1024)
    shape = (rows, g, 4096) if stage == "A" else (rows, g * 1024)
    # Match the engine's fixed layouts: Wo_A is [G,K,N], Wo_B is [N,K].
    weights = [torch.randn(ws, device=d, dtype=torch.bfloat16) for _ in range(count)]
    batches = [[torch.randn(shape, device=d, dtype=torch.bfloat16) for _ in range(count)]
               for _ in range(args.draws)]
    native = prepare(stage, "native", weights)
    refs = [native(i, x) for batch in batches for i, x in enumerate(batch)]
    depth = args.depth
    g0, reference_out = capture(make_chain(native, batches[0]), depth=depth)
    assert torch.equal(reference_out, refs[count - 1])
    for spec in specs:
        tag = {"stage": stage, "spec": spec, "rows": rows, "tp": args.tp}
        try:
            fn = prepare(stage, spec, weights)
            ys = [fn(i, x) for batch in batches for i, x in enumerate(batch)]
            diff = check(refs, ys)
            if diff["neq"] and not args.allow_rounding:
                emit(**tag, **diff, status="different")
                continue
            graph, y = capture(make_chain(fn, batches[0]), depth=depth)
            assert torch.equal(ys[count - 1], y), "eager / captured output differs"
            stats = paired(g0, graph, count * depth)
            emit(**tag, **diff, **stats, status="ok" if not diff["neq"] else "different")
            del graph, y
        except Exception as exc:
            if not args.skip_errors:
                raise
            emit(**tag, status="failed", error=f"{type(exc).__name__}: {str(exc)[-320:]}")


def run_pair(args, rows):
    from bench_attention import capture

    d, g, count = args.device, 8 // args.tp, args.weights
    wa = [torch.randn(g, 4096, 1024, device=d, dtype=torch.bfloat16) for _ in range(count)]
    wb = [torch.randn(5120, g * 1024, device=d, dtype=torch.bfloat16) for _ in range(count)]
    x = [torch.randn(rows, g, 4096, device=d, dtype=torch.bfloat16) for _ in range(count)]

    def make_pair(a, b):
        a_fn = prepare("A", a, wa)
        b_fn = prepare("B", b, wb)

        def one(i, inp):
            return b_fn(i, a_fn(i, inp).view(rows, -1))
        return one

    native = make_pair("native", "native")
    refs = [native(i, v) for i, v in enumerate(x)]
    g0, y0 = capture(make_chain(native, x), depth=args.depth)
    assert torch.equal(y0, refs[-1])
    for spec in args.pairs.split(","):
        mode_a, mode_b = spec.split("+")
        fn = make_pair(mode_a, mode_b)
        ys = [fn(i, v) for i, v in enumerate(x)]
        diff = check(refs, ys)
        tag = {"stage": "AB", "spec": spec, "rows": rows, "tp": args.tp, "weights": count}
        if diff["neq"] and not args.allow_rounding:
            emit(**tag, **diff, status="different")
            continue
        graph, y = capture(make_chain(fn, x), depth=args.depth)
        assert torch.equal(ys[-1], y), "eager / captured pair differs"
        stats = paired(g0, graph, count * args.depth)
        emit(**tag, **diff, **stats, status="ok" if not diff["neq"] else "different")
        del graph, y, fn


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--tp", type=int, choices=(1, 2), default=2)
    p.add_argument("--device", default="npu:0")
    p.add_argument("--rows", default="6,5,4")
    p.add_argument("--a", default=",".join(A_SPECS))
    p.add_argument("--b", default=",".join(B_SPECS + ("nz_mm",)))
    p.add_argument("--pairs", default="", help="Wo_A+Wo_B pairs, comma-separated, replaces separate tests")
    p.add_argument("--weights", type=int, default=8)
    p.add_argument("--draws", type=int, default=2)
    p.add_argument("--depth", type=int, default=5)
    p.add_argument("--allow-rounding", action="store_true")
    p.add_argument("--skip-errors", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(2)
    if args.cpu:
        verify_cpu(8 // args.tp)
        return
    import torch_npu
    torch.npu.set_device(args.device)
    torch.npu.config.allow_internal_format = True
    torch.manual_seed(1214)
    import triton
    properties = triton.runtime.driver.active.utils.get_device_properties(torch.npu.current_device())
    emit(kind="settings", aic=properties.get("num_aicore"), aiv=properties.get("num_vectorcore"), **vars(args))
    for rows in map(int, args.rows.split(",")):
        if rows not in (4, 5, 6):
            assert 1 <= rows <= 512 and not args.pairs and ":" not in (args.a + args.b)
        if args.pairs:
            run_pair(args, rows)
            continue
        for stage, names in (("A", args.a), ("B", args.b)):
            if names:
                run_stage(args, stage, rows, names.split(","))
    torch.npu.synchronize()
    print("DONE", flush=True)


if __name__ == "__main__":
    with torch.inference_mode():
        main()
