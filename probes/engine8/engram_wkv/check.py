"""Graph check and warm-weight timing, one device only."""
import argparse
import json
import math
import statistics

import torch
import torch_npu

from wkv import M, N, K, prepare, check_equal, probe_orders, runs


@torch.inference_mode()
def bench(args, stream):
    gen = torch.Generator(device='npu').manual_seed(1234)
    w = torch.randn((N, K), generator=gen, device='npu').bfloat16()
    x = torch.randn((M, K), generator=gen, device='npu').bfloat16()
    orders = probe_orders(w.device)
    variants = {'native': lambda inp: torch.nn.functional.linear(inp, w)}
    for c in args.cores:
        variants[f'cube{c}'] = prepare(w, c, orders)
    graphs = {}
    for name, op in variants.items():
        for _ in range(3):
            op(x)
        stream.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            for _ in range(args.unroll):
                y = op(x)
        graphs[name] = (graph, y)
    times = {name: [] for name in variants}
    for j in range(args.rounds + 2):
        x.copy_(torch.randn((M, K), generator=gen, device='npu').bfloat16() * (1., .125, 4.)[j % 3])
        ref = torch.nn.functional.linear(x, w)
        for name in (list(graphs) if j % 2 == 0 else list(reversed(graphs))):
            graph, y = graphs[name]
            graph.replay()
            check_equal(y, ref)
            start, stop = (torch.npu.Event(enable_timing=True) for _ in range(2))
            start.record(stream)
            for _ in range(args.replays):
                graph.replay()
            stop.record(stream)
            stop.synchronize()
            if j >= 2:
                times[name].append(start.elapsed_time(stop) * 1000 / (args.replays * args.unroll))
            check_equal(y, ref)
    for name, samples in times.items():
        print(json.dumps(dict(variant=name, tiles=len(runs(orders)), checks=2*(args.rounds+2),
                              mismatches=0, replays_per_round=args.replays, rounds=args.rounds, ops_per_graph=args.unroll,
                              median_us=statistics.median(samples),
                              p95_us=sorted(samples)[math.ceil(.95*len(samples))-1])))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--cores', type=int, nargs='+', default=[4, 6])
    parser.add_argument('--rounds', type=int, default=16)
    parser.add_argument('--unroll', type=int, default=32)
    parser.add_argument('--replays', type=int, default=8)
    args = parser.parse_args()
    if min(args.rounds, args.replays, args.unroll) < 1 or len(set(args.cores)) != len(args.cores):
        parser.error('Rounds, unroll and replays must be positive, and core counts distinct')
    torch.npu.set_device(args.device)
    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        bench(args, stream)
