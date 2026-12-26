"""T5 draft routing on 128 local experts with three choices per query."""
import ctypes as ct
import json
import os
from pathlib import Path
import random
import statistics as st

import numpy as np
import torch
import torch_npu as n
from nzcheck import load_custom, scenario, native, padded_down


class Draft:
    def __init__(self, stream, qmode=1, umode=2, dmode=3):
        assert os.getenv('TASK_QUEUE_ENABLE') == '0'
        lib = ct.CDLL(str(Path(os.getenv('NZ5_LIB', 'libnz5.so')).resolve()))
        self.stream = stream.npu_stream
        assert qmode in range(3) and umode in range(32) and dmode in range(16)
        self.modes = qmode, umode, dmode
        for name, count, mode in (('quant', 4, True), ('up', 6, True), ('act', 7, False),
                                  ('down', 6, True), ('pad', 6, True), ('sum', 7, False)):
            fn = getattr(lib, 'nz5_' + name)
            fn.argtypes = [ct.c_void_p] * count + ([ct.c_int] if mode else [])
            fn.restype = None
            setattr(self, name, fn)

    def __call__(self, up, down, x, ids, p):
        assert torch.npu.current_stream().npu_stream == self.stream
        assert x.shape == (5, 5120) and x.dtype == torch.bfloat16 and x.device.type == 'npu'
        assert ids.shape == p.shape == (5, 3) and ids.dtype == torch.int32 and p.dtype == torch.float32
        assert all(t.device == x.device and t.is_contiguous() for t in (*up, *down, x, ids, p))
        assert down[0].shape[1] in (288, 320)
        for (w, sc, bias), k, size in ((up, 5120, 576), (down, down[0].shape[1], 5120)):
            assert w.shape == (128, k, size//8) and n.get_npu_format(w) == 29 and w.dtype == torch.int32
            assert sc.dtype == torch.int64 and bias.dtype == torch.float32
            assert sc.numel() == bias.numel() == 128 * size
        q = x.new_empty(x.shape, dtype=torch.int8)
        sx = p.new_empty(5)
        raw = x.new_empty((30, 576), dtype=torch.float16)
        mid = q.new_empty((15, 320))
        sm = p.new_empty(15)
        out = raw.new_empty((30, 5120))
        y = torch.empty_like(x)
        s = self.stream
        self.quant(s, x.data_ptr(), q.data_ptr(), sx.data_ptr(), self.modes[0])
        self.up(s, *(v.data_ptr() for v in (q, ids, up[0], up[1], raw)), self.modes[1])
        self.act(s, *(v.data_ptr() for v in (raw, ids, up[2], sx, mid, sm)))
        fn = self.down if down[0].shape[1] == 288 else self.pad
        fn(s, *(v.data_ptr() for v in (mid, ids, down[0], down[1], out)), self.modes[2])
        self.sum(s, *(v.data_ptr() for v in (out, down[2], sm, ids, p, y)))
        return y


@torch.inference_mode()
def check(stream, phase, best=None, seed=3071):
    rng = random.Random(seed)
    gen = torch.Generator(device='npu').manual_seed(seed)
    count = 96 if phase == 'confirm' else 32
    # Include eight different steps in one replay to amortize launch time.
    layers = 24
    labels = np.load('routes.npz')['draft128'][:count+7].astype(np.int32)
    assert labels.max() < 128 and labels.min() >= 0
    tags = torch.tensor(labels, device='npu').view(count+7, 3, 5, 3)
    ids = torch.empty(layers, 16, dtype=torch.int32, device='npu')[:, :15].view(layers, 5, 3)
    p = torch.empty(layers, 16, device='npu')[:, :15].view(layers, 5, 3)
    x = torch.empty(layers, 5, 5120, dtype=torch.bfloat16, device='npu')
    def change(j):
        j %= count
        ids.copy_(tags[j:j+8].view(layers, 5, 3))
        x.normal_(generator=gen)
        p.uniform_(generator=gen)
        p.div_(p.sum(-1, keepdim=True))
    change(0)
    shards = []
    for j in range(3):
        up, down, *_ = scenario(5, 128, 3, seed + j)
        shards.append((up, down, padded_down(down)))
    def run(op, k):
        out = []
        for i in range(layers):
            up, down, pad = shards[i%3]
            if k == 0:
                y = native(up, pad, x[i], ids[i], p[i])[0]
            else:
                y = op(up, pad if k == 320 else down, x[i], ids[i], p[i])
            out.append(y)
        return out
    def match(out, ref, key):
        y = torch.stack(out).cpu()
        if not torch.equal(y, ref):
            diff = y != ref
            j = tuple(torch.nonzero(diff)[0].tolist())
            raise ValueError((key, int(diff.sum()), j, y[j].item(), ref[j].item()))
    if phase == 'up':
        keys = [(320, 1, i, 3) for i in range(32)]
    elif phase == 'down':
        keys = [(k, 1, best[0], d) for k in (288, 320) for d in range(16)]
    else:
        assert phase == 'confirm'
        keys = [(k, q, best[0], d) for k, d in [(288, best[1]), (320, best[2])] for q in range(3)]
    graphs = {}
    for key in [(0,), *keys]:
        k = key[0]
        op = Draft(stream, *key[1:]) if k else None
        values = run(op, k)
        stream.synchronize()
        if k == 0:
            ref = torch.stack(values).cpu()
        else:
            match(values, ref, key)
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            y = run(op, k)
        graphs[key] = graph, y
    order = list(graphs)
    times = {key: [] for key in order}
    for j in range(-5, count):
        change(j)
        rng.shuffle(order)
        events = {}
        for key in order:
            a, b = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
            a.record()
            graphs[key][0].replay()
            b.record()
            events[key] = a, b
        stream.synchronize()
        if j < 0:
            continue
        ref = torch.stack(graphs[0,][1]).cpu()
        assert torch.isfinite(ref).all()
        for key, (a, b) in events.items():
            times[key].append(round(a.elapsed_time(b)*1000/layers, 6))
            if key != (0,):
                match(graphs[key][1], ref, (key, j))
    for key, v in times.items():
        print(json.dumps(dict(phase=phase, key=key, seed=seed, layers=layers, median=st.median(v), mean=st.mean(v),
                              checked=count*ref.numel(), us=v)), flush=True)
    pick = lambda k: min((key for key in keys if key[0] == k), key=lambda key: st.median(times[key]))
    if phase == 'up':
        return (pick(320)[2],)
    if phase == 'down':
        return best[0], pick(288)[3], pick(320)[3]


if __name__ == '__main__':
    assert __debug__
    torch.npu.set_device(0)
    torch.npu.config.allow_internal_format = True
    load_custom()
    s = torch.npu.Stream()
    s.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(s):
        w1 = check(s, 'up')
        best = check(s, 'down', w1, 3256)
        check(s, 'confirm', best, 8382)
        check(s, 'confirm', best, 6741)
