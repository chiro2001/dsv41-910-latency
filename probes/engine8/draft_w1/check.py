import ctypes as C
import json
import random
import statistics as st

import torch
import torch_npu
from pathlib import Path
import os
assert __debug__ and torch.npu.device_count() == 1 and (os.environ.get('TASK_QUEUE_ENABLE') == '0')
torch.npu.set_device(0)
torch.npu.init()
assert '910_9382' in torch.npu.get_device_name(0) and torch.npu.get_device_limit(0)['cube_core_num'] == 24
torch.set_num_threads(1)
torch.manual_seed(452)
rng = random.Random(308)
main = torch.npu.Stream()

def load(path, sym):
    fn = getattr(C.CDLL(str(Path(path).resolve())), sym)
    fn.argtypes = [C.c_void_p] * 6 + [C.c_uint32] * 4
    fn.restype = None
    return fn
old = load('nz.so', 'd5up')
new = load('packed.so', 'lane212')

def offline(w, k, n, width):
    # Preserve the signed nibble order of the original physical NZ bytes.
    out = torch.empty_like(w)
    for j in range(len(w)):
        for i in range(0, 16, 4):
            raw = w[j, i:i + 4].transpose(1, 2).contiguous().view(-1, k, n // 2)
            a, b = raw.view(len(raw), k // 2, 2, -1).half().unbind(2)
            ah, bh = ((a * 0.0625).floor(), (b * 0.0625).floor())
            lo = a - ah * 16.0 + (b - ((b + 8.0) * 0.0625).floor() * 16.0) * 16.0
            hi = ah - (ah * 0.0625).floor() * 16.0 + bh * 16.0
            r = torch.stack((lo, hi), dim=-1).flatten(-2).to(torch.int8).transpose(1, 2).contiguous()
            dst = r.view(len(raw), n // width, width, k // 64, 32).transpose(2, 3).contiguous()
            out[j, i:i + 4].copy_(dst.view_as(w[j, i:i + 4]))
        if (j + 1) % 2 == 0:
            main.synchronize()
    return out
with torch.inference_mode(), torch.npu.stream(main):
    layers = 9
    w = torch.randint(-128, 128, (layers, 16, 72, 5120, 32), dtype=torch.int8, device='npu')
    z = offline(w, 5120, 4608, 256)
    sx = (torch.rand(layers, 16, 4608, device='npu') * 0.0004 + 0.0002).view(torch.int32).long()
    ids = torch.zeros(layers, 24, dtype=torch.int32, device='npu')
    x = torch.randint(-128, 128, (layers, 5, 5120), dtype=torch.int8, device='npu')
    meta = torch.zeros(layers, 24, dtype=torch.int32)
    graphs = {}
    for plan in (0, 9, 10, 11, 12):
        y = torch.empty(layers, 16, 10, 4608, device='npu', dtype=torch.float16)
        args = [(main.npu_stream, x[j].data_ptr(), ids[j].data_ptr(), (z if plan else w)[j].data_ptr(), sx[j].data_ptr(), y[j].data_ptr(), 0, 18 if plan else 24, 4 if plan else 0, plan or 14) for j in range(layers)]

        def invoke():
            for a in args:
                (new if plan else old)(*a)
        invoke()
        main.synchronize()
        g = torch.npu.NPUGraph()
        with torch.npu.graph(g, stream=main):
            for repeat in range(8):
                invoke()
        graphs[plan] = (g, y)
    groups = {}
    for n in (1, 2, 3, 4, 6, 15):
        results = {p: [] for p in graphs}
        # Keep the eight replays per capture to avoid timing host submission gaps.
        for j in range(-2, 40):
            for t in range(layers):
                meta[t, 16:21] = 0
                for q, h in enumerate(rng.sample(range(16), n)):
                    meta[t, 16 + q % 5] |= 1 << h
            ids.copy_(meta)
            x.random_(-128, 128)
            events = {}
            for p in rng.sample(list(graphs), len(graphs)):
                graph, y = graphs[p]
                y.fill_(0)
                a, b = (torch.npu.Event(enable_timing=True) for _ in range(2))
                a.record()
                graph.replay()
                b.record()
                events[p] = (a, b)
            main.synchronize()
            for p, (a, b) in events.items():
                if j >= 0:
                    results[p].append(a.elapsed_time(b) * 1000 / layers / 8)
                if p and (j < 2 or j == 39):
                    assert torch.equal(graphs[0][1].view(torch.int16), graphs[p][1].view(torch.int16)), (n, p, j)
        groups[n] = results
        print('D212', n, [(p, round(st.median(v), 3), sum((a < b for a, b in zip(v, results[0])))) for p, v in results.items()], flush=True)
    Path('timings.json').write_text(json.dumps(groups))
