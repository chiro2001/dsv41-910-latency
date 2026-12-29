"""Compare two T6 Wo_B schedules on identical inputs and captured NPU graphs."""
import json
import os
from pathlib import Path
import random
import statistics
import sys

import torch
import torch_npu  # Registers the NPU backend.


def random_tensor(*shape, bf=False, scale=.125):
    x = torch.randn(shape, dtype=torch.float32, device="npu") * scale
    return x.bfloat16() if bf else x


def main():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    torch.npu.set_device(0)
    torch.manual_seed(1486)
    torch.npu.manual_seed_all(1486)
    torch.ops.load_library(str(Path(__file__).with_name("entry.so").resolve()))
    layers = int(os.getenv("L", "40"))
    repeats = int(os.getenv("N", "72"))
    assert 1 <= layers <= 40 and repeats > 0
    plans = [int(v) for v in os.getenv("WO_PLANS", "0,1").split(",")]
    assert len(plans) == len(set(plans)) >= 2 and set(plans) <= set(range(4))
    mirror = os.getenv("WO_MIRROR", "0") == "1"
    if mirror:
        assert repeats >= 4 and repeats % 2 == 0
    rng = random.Random(382871)
    stream = torch.npu.Stream()
    torch.npu.set_stream(stream)
    r = random_tensor
    wo_x = r(layers, 6, 1024, bf=True)
    # Generate directly in the 20-stripe Wo_B layout.
    w20 = r(layers, 20, 64, 256, 16, bf=True, scale=.03125)
    inputs = [r(layers, 6, 4, 5120, bf=True), r(layers, 6, 4), r(layers, 6, 4),
              r(layers, 6, 4, 4), r(layers, 24, 20480, scale=.003),
              r(layers, 8)[:, :3], r(layers, 24), r(layers, 5120, bf=True)]
    packed = r(layers, 12, 320, 32, 16, bf=True, scale=.023)
    bias = r(layers, 384)

    def run(plan):
        outputs = []
        for i in range(layers):
            wo = torch.empty((6, 5120), dtype=torch.bfloat16, device="npu")
            xs = [wo] + [v[i] for v in inputs]
            result = torch.ops.lxr_wo_gate.run(
                wo_x[i], w20[i], xs, packed[i], bias[i], 48 * (i % 8), plan)
            outputs.append([wo] + list(result))
        return outputs

    graphs, outputs, events = {}, {}, {}
    for plan in plans:
        run(plan)
        stream.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            outputs[plan] = run(plan)
        graph.replay()
        stream.synchronize()
        graphs[plan] = graph
        events[plan] = (torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True))

    def audit(index):
        def raw(plan):
            return [torch.stack(list(z)).contiguous().view(torch.uint8).cpu()
                    for z in zip(*outputs[plan], strict=True)]

        ref = raw(plans[0])
        for plan in plans[1:]:
            diffs = [torch.count_nonzero(x != y).item() for x, y in zip(ref, raw(plan), strict=True)]
            assert len(diffs) == 13 and not any(diffs), (index, plan, diffs)
        print("byte match", index, layers, len(ref), plans, flush=True)

    audit(-1)
    order = plans.copy()
    results = {p: [] for p in plans}
    for j in range(repeats + 6):
        if not mirror or j % 2 == 0:
            wo_x.normal_(std=[.25, .125, .5][j % 3])
            inputs[0].normal_(std=[1., .25, .5][j % 3])
            bias.normal_(std=.25)
        if j % 2 == 0:
            rng.shuffle(order)
        else:
            order.reverse()
        for plan in order:
            start, end = events[plan]
            start.record()
            graphs[plan].replay()
            end.record()
        stream.synchronize()
        if j in (0, 2, repeats // 2, repeats + 5):
            audit(j)
        if j >= 6:
            for plan, (start, end) in events.items():
                results[plan].append(start.elapsed_time(end) * 1000 / layers)
    for plan, times in results.items():
        delta = [x - y for x, y in zip(times, results[plans[0]], strict=True)]
        if mirror:
            paired = [(x + y) * .5 for x, y in zip(delta[::2], delta[1::2], strict=True)]
            print("plan", plan, "mirrored wins", sum(d < 0 for d in paired), len(paired))
        print("plan", plan, "mean_us", round(statistics.mean(times), 4),
              "median_us", round(statistics.median(times), 4),
              "delta_us", round(statistics.mean(delta), 4),
              "wins", sum(d < 0 for d in delta), len(delta))
    if len(sys.argv) > 1:
        Path(sys.argv[1]).write_text(json.dumps(results))


if __name__ == "__main__":
    main()
