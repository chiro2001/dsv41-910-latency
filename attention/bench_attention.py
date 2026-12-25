"""Single-device NPU validation and replay microbenchmarks. Run only on a leased DIE."""
from __future__ import annotations

import argparse
import gc
import json
import statistics
import time

import torch
import torch_npu

from attention910 import AttentionPlan, Attention910, BF16, DraftContext
from verify_attention import close, verify_core, verify_draft


def record(kind, **vals):
    print(json.dumps({"kind": kind, **vals}, sort_keys=True), flush=True)


def capture(call, depth=1):
    s = torch.npu.Stream()
    s.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(s):
        for _ in range(3):
            y = call()
    s.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=s):
        for _ in range(depth):
            y = call()
    graph.replay()
    torch.npu.synchronize()
    return graph, y


def timed(name, call, depth=32, per_call=1, count=7, replays=5):
    g, y = capture(call, depth)
    for _ in range(4):
        g.replay()
    torch.npu.synchronize()
    starts = [torch.npu.Event(enable_timing=True) for _ in range(count)]
    ends = [torch.npu.Event(enable_timing=True) for _ in range(count)]
    wall = time.perf_counter()
    for a, b in zip(starts, ends):
        a.record()
        for _ in range(replays):
            g.replay()
        b.record()
    torch.npu.synchronize()
    per = replays * depth * per_call
    wall_us = 1e6 * (time.perf_counter() - wall) / per / count
    samples = [a.elapsed_time(b) * 1000 / per for a, b in zip(starts, ends)]
    median = statistics.median(samples)
    record("latency_us", name=name, median=round(median, 3), low=round(min(samples), 3),
           high=round(max(samples), 3), wall_mean=round(wall_us, 3), captures=depth,
           per_call=per_call, replays=replays, samples=count)
    return median


def state(plan, i):
    layer = Attention910(plan, i)
    layer.swa.normal_()
    if layer.ratio:
        layer.long.normal_()
    if layer.ratio == 2 and layer.src == i:
        layer.ring.normal_()
    return layer


def check_graph(plan, start):
    d = plan.device
    x = torch.randn(6, 5120, dtype=BF16, device=d)
    positions = torch.arange(start, start + 6, device=d)
    draft_pos = positions[:5].clone()
    draft = [state(plan, i) for i in (40, 41, 42)]
    target = [state(plan, i) for i in (0, 2, 3, 20, 21)]
    ctx = DraftContext(draft)

    def run():
        s = plan.prepare(positions)
        ds = plan.prepare(draft_pos, draft=True)
        out = [a(x, s) for a in target]
        ctx(x, positions - 6)
        out.extend(a(x[:5], ds) for a in draft)
        return torch.cat(out)

    eager = run().clone()
    g, y = capture(run)
    init = close(y.cpu(), eager.cpu(), 1e-3, "same graph")
    all_errors = []
    for i in (0, 1, 126, 127, 506, 505):
        if i + 6 > plan.max_len:
            continue
        positions.copy_(torch.arange(i, i + 6, device=d))
        draft_pos.copy_(torch.arange(i, i + 5, device=d))
        x.normal_()
        ref = run().clone()
        g.replay()
        err = close(y.cpu(), ref.cpu(), 1e-3, f"graph @ {i}")
        all_errors.append(err)
    record("graph_validation", tp=plan.tp, backend=plan.backend, initial=init, dynamic=all_errors)


def qli_compare(plan):
    assert plan.full_indexer
    x = torch.randn(6, 5120, dtype=BF16, device=plan.device)
    for k, ks in plan.index_kv.values():
        k.copy_(torch.randint(-80, 81, k.shape, device=k.device, dtype=k.dtype))
        ks.fill_(0.01)
    layers = [state(plan, i) for i in (2, 20, 24)]
    pos = torch.arange(6, device=plan.device)

    def run():
        s = plan.prepare(pos)
        outputs = []
        for layer in layers:
            layer(x, s)
            outputs.append(s.native[layer.ratio]["cmp_sparse_indices"])
        return torch.stack(outputs)

    g, out = capture(run)
    for i in (0, 1, 5, 126, 127, 248, 255, 505, 506):
        if i + 6 > plan.max_len:
            continue
        pos.copy_(torch.arange(i, i + 6, device=plan.device))
        x.normal_()
        g.replay()
        actual = out.cpu().squeeze(2)
        expected = torch.stack([plan.selected[r].index_select(0, pos.int()).cpu() for r in (2, 1, 1)]).squeeze(2)
        if not torch.equal(actual, expected):
            diff = torch.where(actual != expected)
            j = tuple(a[0] for a in diff)
            raise AssertionError((i, j, actual[j], expected[j]))
        record("qli_exact", start=i, tested_layers=[2, 20, 24], padding=-1)
    timed("qli_verify_3_layers", run, depth=1, count=7, replays=5)


def profile(plan, start):
    d = plan.device
    pos = torch.arange(start, start + 6, device=d)
    x = torch.randn(6, 5120, dtype=BF16, device=d)
    print("Profiling with random nonempty caches", flush=True)
    s = plan.prepare(pos)
    timed("prepare", lambda: plan.prepare(pos), depth=12)
    for i in (0, 2, 3, 20, 21, 40):
        layer = state(plan, i)
        if i >= 40:
            s = plan.prepare(pos[:5], True)
        h = x[:s.positions.numel()]
        q = layer.project(h, s)
        if layer.src == i:
            layer.publish(h, s)
        attn = layer.attend(q, s)
        if i in (3, 40):
            timed(f"L{i}.project", lambda: layer.project(h, s))
            timed(f"L{i}.output", lambda: layer.output(attn, s))
        if layer.src == i:
            timed(f"L{i}.publish", lambda: layer.publish(h, s))
        timed(f"L{i}.attend", lambda: layer.attend(q, s))
        timed(f"L{i}.full", lambda: layer(h, s))
    drafts = [state(plan, i) for i in (40, 41, 42)]
    ctx = DraftContext(drafts)
    timed("draft_ctx", lambda: ctx(x, pos))


def stack(plan, start, *, full=False):
    d = plan.device
    pos = torch.arange(start, start + 6, device=d)
    x = torch.randn(6, 5120, dtype=BF16, device=d)
    ids = list(range(40)) if full else [0, 2, 3, 4, 5, 20, 21, 22, 23, 24]
    layers = [state(plan, i) for i in ids]
    drafts = [state(plan, i) for i in (40, 41, 42)]
    ctx = DraftContext(drafts)

    def target():
        s = plan.prepare(pos)
        for a in layers:
            y = a(x, s)
        return y

    def draft():
        ctx(x, pos - 6)
        s = plan.prepare(pos[:5], draft=True)
        for a in drafts:
            y = a(x[:5], s)
        return y

    target_us = timed("target_" + str(len(ids)), target, depth=1, count=9, replays=4)
    draft_us = timed("draft_ctx_and_3", draft, depth=1, count=9, replays=4)
    record("attention_stack", tp=plan.tp, target_layers=ids, target_us=target_us, draft_us=draft_us,
           keep_index=plan.keep_index, full_indexer=plan.full_indexer, backend=plan.backend)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="npu:0")
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--start", type=int, default=250)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--backend", default="auto")
    ap.add_argument("--no-custom", action="store_true")
    ap.add_argument("--keep-index", action="store_true")
    ap.add_argument("--full-indexer", action="store_true")
    ap.add_argument("--nz", default="kn")
    ap.add_argument("--wo-a", default="tbmm")
    ap.add_argument("--wo-b", default="nd")
    ap.add_argument("--separate-quant", action="store_true")
    ap.add_argument("--cache-metadata", action="store_true")
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--fused-qnorm", action="store_true")
    ap.add_argument("--bf16-c2", action="store_true")
    ap.add_argument("--cases", default="verify,graph,profile,stack")
    args = ap.parse_args()
    print(args)
    torch.set_num_threads(2)
    torch.npu.set_device(args.device)
    torch.npu.config.allow_internal_format = True
    torch.manual_seed(9887)
    nz = False if args.nz == "off" else args.nz
    start = min(args.max_len - 6, args.start)
    plan = AttentionPlan(args.device, max_len=args.max_len, tp=args.tp,
                         backend=args.backend, keep_index=args.keep_index, full_indexer=args.full_indexer,
                         custom=not args.no_custom, nz=nz, strict_c2=not args.bf16_c2,
                         wo_a=args.wo_a, wo_b=args.wo_b, fused_qnorm=args.fused_qnorm, fast=args.fast,
                         separate_quant=args.separate_quant, cache_metadata=args.cache_metadata)
    print("Created plan", flush=True)
    for case in args.cases.split(","):
        print("Case", case, flush=True)
        if case == "verify":
            verify_core(plan, (Attention910(plan, i) for i in (0, 2, 20, 40)))
            verify_draft(plan)
        elif case == "graph":
            check_graph(plan, start)
        elif case == "profile":
            profile(plan, start)
        elif case == "stack" or case == "full":
            stack(plan, start, full=case == "full")
        elif case == "rounding":
            from quant_check import check
            check(plan)
        elif case == "cube":
            from cube910 import experiment
            experiment(plan)
        elif case == "compare":
            from compare_vllm import check
            check(plan)
        elif case == "layout":
            from layout910 import run
            run(plan)
        elif case == "qli":
            qli_compare(plan)
        else:
            raise ValueError(case)
        torch.npu.synchronize()
        gc.collect()
    print("PASS", flush=True)


if __name__ == "__main__":
    with torch.inference_mode():
        main()
