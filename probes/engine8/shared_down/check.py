"""Compare the T6 shared-expert projection in two 2-Cube implementations."""
import argparse
import json
import random
from statistics import mean, median

import torch
import torch_npu  # noqa: F401


def reference(x, w, ws, xs):
    # 20 panels of 256 output channels, each split into nine K32 tiles.
    matrix = w.cpu().permute(0, 2, 1, 3).reshape(5120, 288).int()
    product = x.cpu().int() @ matrix.t()
    return (product.float() * (ws.float().cpu() * xs.cpu()[:, None])).bfloat16()


@torch.inference_mode()
def run(stream, trials):
    layers = 40
    iterations = 6
    torch.manual_seed(54)
    order = random.Random(1046)
    x = torch.empty(layers, 6, 288, dtype=torch.int8, device='npu')
    w = torch.empty(layers, 20, 9, 256, 32, dtype=torch.int8, device='npu')
    ws = torch.empty(layers, 5120, dtype=torch.bfloat16, device='npu')
    # Pad the row stride so every 6-scalar view begins on a 32-byte boundary.
    xs = torch.empty(layers, 8, dtype=torch.float32, device='npu')[:, :6]
    x.random_(-128, 128)
    w.random_(-128, 128)
    ws.uniform_(.0001, .004)
    xs.uniform_(.0001, .04)
    args = list(zip(x, w, ws, xs))

    def launch(plan):
        if plan == 0:
            return [torch.ops.lxr_share8.down(*item, 7, None) for item in args]
        return [torch.ops.lxr_d84.down(*item, plan) for item in args]

    graphs = {}
    for plan in range(11):
        launch(plan)
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            output = launch(plan)
        for _ in range(iterations):
            graph.replay()
        graphs[plan] = graph, output
    stream.synchronize()
    for case in range(12):
        x.random_(-128, 128)
        w.random_(-128, 128)
        if case < 3:
            x.fill_((-128, 127, 0)[case])
        if case == 3:
            w.fill_(-128)
        ws.uniform_(.00001, .004)
        xs.uniform_(.00001, .04)
        graphs[0][0].replay()
        ref = torch.stack(graphs[0][1]).cpu().view(torch.int16)
        idx = (case * 7) % layers
        cpu = reference(*args[idx]).view(torch.int16)
        if not torch.equal(ref[idx], cpu):
            raise RuntimeError(('baseline vs CPU', case, idx, int((ref[idx] != cpu).sum())))
        for plan in range(1, 11):
            graph, out = graphs[plan]
            for tile in out:
                tile.fill_(float('nan'))
            graph.replay()
            result = torch.stack(out).cpu().view(torch.int16)
            if not torch.equal(ref, result):
                raise RuntimeError(('candidate vs baseline', plan, case, int((ref != result).sum())))
    print(json.dumps(dict(bf16_per_plan=12 * layers * 6 * 5120, cpu_reference_elements=12 * 6 * 5120,
                          checked_plans=10, mismatches=0)), flush=True)
    # Plan 4 is the engine candidate. Include additional plans only in checks
    # to avoid attributing the results of a multi-way sweep to an A/B test.
    plans = [0, 4]
    times = {p: [] for p in plans}
    for j in range(trials):
        if j % 2:
            plans.reverse()
        else:
            order.shuffle(plans)
        for plan in plans:
            a, b = [torch.npu.Event(enable_timing=True) for _ in range(2)]
            a.record(stream)
            for _ in range(iterations):
                graphs[plan][0].replay()
            b.record(stream)
            b.synchronize()
            times[plan].append(a.elapsed_time(b) * 1000 / (layers * iterations))
    print(json.dumps(dict(trials=trials, wins=sum(x > y for x, y in zip(times[0], times[4])),
                          median_us={p: median(t) for p, t in times.items()},
                          mean_us={p: mean(t) for p, t in times.items()})))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('control')
    parser.add_argument('candidate')
    parser.add_argument('--trials', type=int, default=60)
    opt = parser.parse_args()
    if opt.trials < 2 or opt.trials % 2:
        parser.error('Use a positive even trial count')
    if torch.npu.device_count() != 1:
        parser.error('Expose exactly one authorized NPU')
    torch.npu.set_device(0)
    torch.ops.load_library(opt.control)
    torch.ops.load_library(opt.candidate)
    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        run(stream, opt.trials)


if __name__ == '__main__':
    main()
