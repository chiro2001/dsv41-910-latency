"""Pair EP8 local expert schedules with a real W8 side stream on one 910C DIE."""
import argparse
import ctypes as c
import json
import os
from pathlib import Path
import random
from statistics import median
import sys

import torch
import torch_npu

from check import load, outputs, routing

ROOT = Path(os.environ["EP_PROJECT_ROOT"]) if "EP_PROJECT_ROOT" in os.environ else Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from moe.fast_moe import load_custom  # noqa: E402


def main(args, window=None):
    if not __debug__ or os.getenv("TASK_QUEUE_ENABLE") != "0" or torch.npu.device_count() != (2 if window else 1):
        raise RuntimeError("Check visible device count, assertions and TASK_QUEUE_ENABLE=0")
    vendor = Path(os.getenv("VLLM_ASCEND_DIR", "/vllm-workspace/vllm-ascend/vllm_ascend"))
    vendor /= "_cann_ops_custom/vendors/custom_transformer"
    if any(str(path) not in os.environ.get(name, "").split(":") for path, name in (
            (vendor, "ASCEND_CUSTOM_OPP_PATH"), (vendor / "op_api/lib", "LD_LIBRARY_PATH"))):
        raise RuntimeError("Load the same custom_transformer OPP as vLLM before launching")
    device = window.rank if window else 0
    torch.npu.set_device(device)
    if torch.npu.get_device_limit(device)["cube_core_num"] != 24 or "910_93" not in torch.npu.get_device_name(device):
        raise RuntimeError("Expected a 24-Cube 910C")
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    stream = torch.npu.Stream()
    torch.npu.set_stream(stream)
    load_custom()
    torch.ops.load_library(str(args.share.resolve(strict=True)))
    torch.ops.load_library(str(args.d84.resolve(strict=True)))
    separate = load(args.lib / "waves.so", False)
    fused = c.CDLL(str((args.lib / "adaptive.so").resolve(strict=True))).run61
    fused.argtypes = [c.c_void_p] * 15 + [c.c_uint32, c.c_int]
    fused.restype = None
    side = torch.npu.Stream()
    first = args.rank * 48

    def rand(*shape):
        return torch.randint(-127, 128, shape, dtype=torch.int8, device="npu")

    def scale(n):
        return torch.full((48, n), 2.0**-15, dtype=torch.float32, device="npu").view(torch.int32).long()

    def shared(t, dynamic):
        data, q, sx, up, ws, down, ds = t
        if dynamic:
            q, sx = torch_npu.npu_dynamic_quant(data)
        raw = torch.ops.lxr_share8.up(q, up, 17)
        act, ts = torch.ops._C_ascend.npu_dequant_swiglu_quant(
            x=raw, weight_scale=ws, activation_scale=sx, activate_left=True,
            quant_mode=1, swiglu_mode=1, clamp_limit=10.)
        return torch.ops.lxr_d84.down(act, down, ds, ts, 4)

    def node():
        data = torch.randn(6, 5120, device="npu", dtype=torch.bfloat16)
        q, sx = torch_npu.npu_dynamic_quant(data)
        return (data, q, sx, rand(18, 160, 32, 32), torch.rand(576, device='npu').add_(.5)*.0005,
                rand(20, 9, 256, 32), torch.rand(5120, device='npu').add_(.5).bfloat16()*.002)

    def issue(mode, t, params, dynamic):
        side.wait_stream(stream)
        with torch.npu.stream(side):
            z = shared(t, dynamic)
        (fused if mode else separate)(*params, first, mode)
        stream.wait_stream(side)
        return z

    if window and getattr(args, "online", False):
        from online_pair import run
        return run(args, window, rng, stream, side, node, shared)

    x = rand(12, 2560)
    bank = [(rand(48, 72, 5120, 32), scale(4608), rand(48, 80, 2304, 32),
             scale(5120), torch.randn((48, 4608), device="npu"))]
    sx = torch.rand((6,), device="npu").add_(0.1)
    raw = torch.empty((48, 12, 4608), device="npu", dtype=torch.float16)
    ref, test = outputs(), outputs()
    # All addresses in the rotating bank contain identical values. This
    # isolates address reuse without changing the input to the two GEMMs.
    for _ in range(args.layers - 1):
        bank.append(tuple(t.clone() for t in bank[0]))

    def params(labels, buffers, layer=0):
        w, sw, dw, ds, bias = bank[layer]
        info, mid, ts, idx, dy = buffers
        tensors = (x, labels, w, sw, raw, info, bias, sx, mid, ts, idx, dw, ds, dy)
        return [stream.npu_stream, *(t.data_ptr() for t in tensors)]

    if window:
        if args.headroom:
            separate = load(args.headroom, False)
            fused = separate
        from paired import run
        return run(args, window, rng, stream, node, params, issue, outputs)

    if args.mix:
        from mix_check import capture
        return capture(args, rng, stream, node, params, issue, ref, test)

    if args.layout:
        from replay_layout import replay
        return replay(args, rng, stream, node, shared, params, issue, separate, ref, test)

    if args.headroom:
        candidate = load(args.headroom, False)
        control = issue

        def staged(mode, item, buffers, dynamic):
            side.wait_stream(stream)
            with torch.npu.stream(side):
                result = shared(item, dynamic)
            candidate(*buffers, first, mode)
            stream.wait_stream(side)
            return result

        # Poison W1 for each comparison. Otherwise a missed expert can
        # silently reuse a preceding mode's valid values in the same graph.
        t = node()
        for n in range(37):
            labels = routing(rng, n, first)
            raw.zero_()
            for buf in ref:
                buf.zero_()
            reference = control(0, t, params(labels, ref), False)
            expected = raw.clone()
            for mode in range(10):
                raw.zero_()
                for buf in test:
                    buf.zero_()
                got = staged(mode, t, params(labels, test), False)
                for i, (a, b) in enumerate(zip([expected, reference, *ref], [raw, got, *test], strict=True)):
                    assert torch.equal(a.view(torch.uint8), b.view(torch.uint8)), (n, mode, i)
        print("Verified 370 W1, routed, shared comparisons", flush=True)
        issue = staged

    modes = [(rotate, dynamic, m) for rotate in (False, True)
             for dynamic in (False, True) for m in (0, 2, 4)]
    if args.headroom:
        modes = [(True, False, m) for m in range(10)]
    result = dict(seed=args.seed, rank=args.rank, modes=modes, layers=args.layers, timings={})
    nodes = [node() for _ in range(args.layers)]
    for _ in range(3):
        shared(nodes[0], True)
    for n in args.counts:
        batch = [routing(rng, n, first) for _ in nodes]
        graphs, outs = [], []
        for rotate, dynamic, m in modes:
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph, stream=stream):
                z = [issue(m, t, params(item, test, j if rotate else 0), dynamic)
                     for j, (item, t) in enumerate(zip(batch, nodes, strict=True))]
            graphs.append(graph)
            outs.append(z)
        for k in range(3):
            data, q, scales = nodes[-1][:3]
            data.normal_()
            q1, s1 = torch_npu.npu_dynamic_quant(data)
            q.copy_(q1)
            scales.copy_(s1)
            x.random_(-127, 128)
            batch[-1].copy_(routing(rng, n, first))
            expected = shared(nodes[-1], True)
            for buf in ref:
                buf.zero_()
            separate(*params(batch[-1], ref), first, 0)
            length = sum(int(y)//48 == args.rank for y in batch[-1][:36].tolist())
            for mode, graph, z in zip(modes, graphs, outs, strict=True):
                for buf in test:
                    buf.zero_()
                graph.replay()
                stream.synchronize()
                assert torch.equal(z[-1].cpu(), expected.cpu()), ("shared", mode, n, k)
                for i, (a, b) in enumerate(zip(ref, test, strict=True)):
                    if i in (1, 2, 4):
                        size = length * (2 if i == 4 else 1)
                        a, b = a[:size], b[:size]
                    assert torch.equal(a.cpu().view(torch.uint8), b.cpu().view(torch.uint8)), ("route", mode, n, k, i)
        data = [[] for _ in graphs]
        for rep in range(args.pairs + 2):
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
    cli.add_argument("--share", type=Path, default=ROOT / "qkv/build/share8.so")
    cli.add_argument("--d84", type=Path, required=True)
    cli.add_argument("--seed", type=int, default=640)
    cli.add_argument("--rank", type=int, choices=range(8), default=3)
    cli.add_argument("--layers", type=int, choices=range(2, 41), default=25)
    cli.add_argument("--pairs", type=int, choices=range(1, 101), default=14)
    cli.add_argument("--counts", type=int, nargs="+", choices=range(37), default=[8, 4, 6, 10, 2])
    experiments = cli.add_mutually_exclusive_group()
    experiments.add_argument("--headroom", type=Path, help="W1 grid-switch library")
    experiments.add_argument("--layout", type=Path)
    experiments.add_argument("--mix", type=Path, help="directory with mix.so and mix_ticks.so")
    cli.add_argument("--result", type=Path, required=True)
    main(cli.parse_args())
