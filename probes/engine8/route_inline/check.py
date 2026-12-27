"""Compare the device-side T6 routing primitive with the native Ascend operation."""
import argparse
import json
from pathlib import Path

import torch
import torch_npu


def case(i, generator):
    logits = torch.randn(6, 384, generator=generator)
    bias = torch.randn(384, generator=generator) * 0.3
    if i == 0:
        logits.zero_()
        bias.zero_()
    elif i == 1:
        logits.zero_()
        logits[:, [5, 31, 63, 95, 127, 255, 319, 383]] = 1
        bias.zero_()
    elif i == 2:
        logits.fill_(-80)
        bias.zero_()
    elif i == 3:
        logits = torch.arange(384, dtype=torch.float32).repeat(6, 1) / 100
        bias = -logits[0] * 4
    elif i == 4:
        logits.zero_()
        bias.zero_()
        bias[::2] = 1
        bias[::7] = 2
    elif i == 5:
        logits.zero_()
        bias.zero_()
        bias[:6] = 1
        bias[6] = torch.nextafter(torch.tensor(1.0), torch.tensor(2.0))
    elif i == 6:
        logits.mul_(5).round_()
        bias.zero_()
    elif i == 7:
        logits.clamp_(-1, 1).mul_(80)
        bias.zero_()
    elif i % 3 == 0:
        logits.mul_(8).round_()
        bias.mul_(8).round_()
    return logits, bias


@torch.inference_mode()
def run(args):
    torch.npu.set_device(args.device)
    props = torch.npu.get_device_properties(args.device)
    get_limit = getattr(torch.npu, "get_device_limit", None)
    limits = (get_limit(args.device) if get_limit else None) or {}
    cubes = min(props.cube_core_num, int(limits.get("cube_core_num") or props.cube_core_num))
    vectors = min(props.vector_core_num, int(limits.get("vector_core_num") or props.vector_core_num))
    if max(args.grids) > min(cubes, vectors // 2):
        raise ValueError(f"Requested grid exceeds available {cubes}C/{vectors}V")
    stream = torch.npu.Stream()
    torch.npu.set_stream(stream)
    library = Path(__file__).resolve().parent / "build" / "entry.so"
    torch.ops.load_library(str(library))
    logits = torch.empty(6, 384, device="npu")
    bias = torch.empty(384, device="npu")
    gen = torch.Generator().manual_seed(args.seed)
    outputs = {}
    for grid in args.grids:
        for policy in (1, 2):
            outputs[grid, policy] = (
                torch.full((52,), -5, dtype=torch.int32, device="npu"),
                torch.full((52,), -5.0, device="npu"),
            )

    def prepare(i):
        x, b = case(i, gen)
        logits.copy_(x)
        bias.copy_(b)
        for ids, scores in outputs.values():
            ids.fill_(-5)
            scores.fill_(-5)

    def execute():
        scores, ids, _ = torch_npu.npu_moe_gating_top_k(
            logits, k=6, bias=bias, group_select_mode=1, renorm=0,
            norm_type=2, out_flag=False, routed_scaling_factor=1.5,
        )
        for (grid, policy), (idx, weights) in outputs.items():
            torch.ops.dsv41_route_probe.run(
                logits, bias, idx[8:44].view(6, 6), weights[8:44].view(6, 6), grid, policy,
            )
        return ids, scores

    def verify(ref, key):
        for mode, pair in outputs.items():
            for name, expected, actual in zip(("ids", "scores"), ref, pair):
                host = actual.cpu()
                if not (host[:8].eq(-5).all() and host[44:].eq(-5).all()):
                    raise AssertionError((key, mode, name, "guard modified"))
                want = expected.cpu().contiguous().view(torch.uint8)
                got = host[8:44].view(6, 6).view(torch.uint8)
                if not torch.equal(want, got):
                    raise AssertionError((key, mode, name, "different bytes", (want != got).sum().item()))

    for i in range(8):
        prepare(i)
        verify(execute(), ("eager", i))
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream):
        ref = execute()
    for i in range(args.replays):
        prepare(i)
        graph.replay()
        verify(ref, ("graph", i))
    torch.npu.synchronize()
    print(json.dumps(dict(eager=8, graph=args.replays, grids=args.grids, seed=args.seed,
                          policies=[1, 2], checks=["ids", "scores", "guards"], errors=0)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--grids", type=int, nargs="+", choices=(20, 24), required=True)
    parser.add_argument("--seed", type=int, default=32231)
    parser.add_argument("--replays", type=int, default=256)
    args = parser.parse_args()
    if args.replays < 8:
        parser.error("Need at least eight replays to cover tie and range cases")
    run(args)
