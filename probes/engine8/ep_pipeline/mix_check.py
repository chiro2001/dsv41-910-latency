"""Paired timing and per-lane telemetry of T6 on one 910C."""
import ctypes as c
import json

import torch
from mix import MODES


def load(path):
    fn = c.CDLL(str(path.resolve(strict=True))).branch
    fn.argtypes = [c.c_void_p]*27 + [c.c_uint32, c.c_int]
    fn.restype = None
    return fn


def capture(args, rng, stream, node, params, issue, ref, test):
    from check import routing
    run = load(args.mix/'mix.so')
    diagnostic = load(args.mix/'mix_ticks.so')
    first = args.rank*48

    def alloc(*shape, dtype=torch.int32):
        return torch.empty(shape, device="npu", dtype=dtype)

    raw = alloc(6, 576)
    mid = alloc(6, 288, dtype=torch.int8)
    scales = alloc(6, dtype=torch.float32)
    acc = alloc(6, 5120)
    out = alloc(6, 5120, dtype=torch.bfloat16)
    scratch = [raw, mid, scales, acc, out]
    ticks = alloc(max(args.layers, 32), 72, 16, dtype=torch.int64)

    def launch(fn, mode, item, labels, j):
        _, q, sx, u, w, d, ws = item
        pointers = [v.data_ptr() for v in [q, u, raw, w, sx, mid, scales, d, ws, acc, out, ticks[j]]]
        fn(*params(labels, test, j), *pointers, first, mode)
        return out

    nodes = [node() for _ in range(args.layers)]
    batch = [routing(rng, 6, first) for _ in nodes]
    modes = [1, 3, 4, 5]
    report = dict(seed=args.seed, layers=args.layers, modes=MODES, rank=args.rank,
                  ticks={}, calibration=[], timings={}, checks=0)
    for _ in range(3):
        issue(0, nodes[0], params(batch[0], ref), False)

    def equal(a, b):
        return torch.equal(a.cpu().view(torch.uint8), b.cpu().view(torch.uint8))

    def reference(j):
        for t in ref:
            t.zero_()
        return issue(0, nodes[j], params(batch[j], ref, j), False)

    def reset():
        for t in test:
            t.zero_()
        for t in scratch:
            t.fill_(5)

    def compare(y, mode, n):
        assert equal(out, y), ("shared", mode, n)
        for i, (a, b) in enumerate(zip(ref, test, strict=True)):
            assert equal(a, b), ("routed", i, mode, n)
        report["checks"] += 1

    for n in range(37):
        batch[0].copy_(routing(rng, n, first))
        y = reference(0)
        for fn in (run, diagnostic):
            for mode in modes:
                reset()
                launch(fn, mode, nodes[0], batch[0], 0)
                compare(y, mode, n)

    graphs = {}
    for mode in [-1]+modes:
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            for j, (t, b) in enumerate(zip(nodes, batch, strict=True)):
                if mode == -1:
                    z = issue(0, t, params(b, test, j), False)
                else:
                    z = launch(run, mode, t, b, j)
        graphs[mode] = (graph, z)

    # Fit an approximate time axis only. Bracket the same captured sequence
    # measured by device events and clock marks. Leave raw ticks in the file.
    cal = torch.npu.NPUGraph()
    with torch.npu.graph(cal, stream=stream):
        for j in range(args.layers):
            launch(diagnostic, 4, nodes[j], batch[j], j)
    cal.replay()
    stream.synchronize()
    for _ in range(9):
        a, b = (torch.npu.Event(enable_timing=True) for _ in range(2))
        a.record()
        cal.replay()
        b.record()
        stream.synchronize()
        sample = ticks[:args.layers].cpu()
        duration = sample[-1, :, 15].max().item()-sample[0, :, 0].min().item()
        assert duration > 0 and a.elapsed_time(b) > 0
        report["calibration"].append([duration, a.elapsed_time(b)*1000])

    for n in args.counts:
        for labels in batch:
            labels.copy_(routing(rng, n, first))
        snap = len(batch)-1
        y = reference(snap)
        for m, (graph, z) in graphs.items():
            reset()
            graph.replay()
            stream.synchronize()
            assert equal(y, z)
            for i, (a, b) in enumerate(zip(ref, test, strict=True)):
                if i in (1, 2, 4):
                    count = int(((batch[-1][:36].cpu()//48) == args.rank).sum())
                    size = count*(2 if i == 4 else 1)
                    a, b = a[:size], b[:size]
                assert equal(a, b), ("captured", i, m, n)
            report["checks"] += 1
        report["ticks"][n] = {}
        for mode in modes:
            ticks.zero_()
            samples = []
            for j in range(min(args.layers, 8)):
                y = reference(j)
                reset()
                launch(diagnostic, mode, nodes[j], batch[j], j)
                compare(y, mode, n)
                rows = ticks[j].cpu().tolist()
                origin = min(row[0] for row in rows)
                assert origin > 0
                samples.append([[v-origin if v else None for v in row] for row in rows])
            report["ticks"][n][mode] = samples

        times = {m: [] for m in graphs}
        for rep in range(args.pairs+2):
            order = list(graphs)
            rng.shuffle(order)
            pairs = {m: [] for m in graphs}
            for m in order+order[::-1]:
                a, b = (torch.npu.Event(enable_timing=True) for _ in range(2))
                a.record()
                graphs[m][0].replay()
                b.record()
                pairs[m].append((a, b))
            stream.synchronize()
            if rep >= 2:
                for m, events in pairs.items():
                    times[m].append(sum(a.elapsed_time(b) for a, b in events)*500/len(batch))
        report["timings"][n] = times
        print("verified", n, report["checks"], flush=True)
    with args.result.open("x") as f:
        json.dump(report, f, allow_nan=False)
