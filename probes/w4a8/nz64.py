"""Sweep regular NZ 64-channel loads using the T6 high and low INT4 activations."""
import ctypes as ct
import json
import os
from pathlib import Path
import random
import statistics as st

import numpy as np
import torch
import torch_npu as n
from moe.fast_moe import _w4
from nz8 import NZ8


class Plane:
    def __init__(self, stream):
        self.fn = ct.CDLL(str(Path(os.getenv('NZ64_LIB', 'libnz64.so')).resolve())).nz64
        self.fn.argtypes = [ct.c_void_p] * 6 + [ct.c_int]
        self.fn.restype = None
        self.stream = stream.npu_stream
        self.base = NZ8(stream)

    def __call__(self, bits, ids, w, sc, mode):
        assert torch.npu.current_stream().npu_stream == self.stream
        assert -1 <= mode < 48
        assert bits.shape == (6, 5120) and bits.dtype == torch.int8
        assert w.shape == (384, 5120, 72) and w.dtype == torch.int32 and n.get_npu_format(w) == 29
        assert ids.shape == (36,) and ids.dtype == torch.int32
        assert sc.numel() == 384*576 and sc.dtype == torch.int64
        assert all(t.device == w.device and t.is_contiguous() for t in (bits, ids, w, sc))
        y = bits.new_empty((72, 576), dtype=torch.float16)
        fn = self.base.up if mode < 0 else self.fn
        fn(self.stream, *(v.data_ptr() for v in (bits, ids, w, sc, y)), 2 if mode < 0 else mode)
        return y


@torch.inference_mode()
def bench(stream):
    op = Plane(stream)
    seed = 7468
    rng = random.Random(seed)
    gen = torch.Generator(device='npu').manual_seed(seed)
    tags = torch.tensor(np.load('routes.npz')['target128'][:32].astype(np.int32), device='npu').view(32, 40, 36)
    assert tags.min() >= 0 and tags.max() < 384
    ids = tags[0].clone()
    bits = torch.empty((40, 6, 5120), device='npu', dtype=torch.int8)

    def change(i):
        bits.random_(-128, 128, generator=gen)
        ids.copy_(tags[i])

    change(0)
    weights = [_w4(384, 5120, 576, 'npu', gen)[:2] for _ in range(3)]

    def run(mode):
        return [op(bits[j], ids[j], *weights[j%3], mode) for j in range(40)]

    def describe(i,j,y,ref):
        neq = (y!=ref)
        z=tuple(torch.nonzero(neq)[0].tolist())
        planes=torch.nonzero(neq.reshape(40,36,2,9,64).any(-1).any(2)).tolist()
        print('invalid',i,j,int(neq.sum()),planes[:7],y[z].item(),ref[z].item(),flush=True)
    graphs = {}
    for i in range(-1, 48):
        y = torch.stack(run(i)).cpu()
        if i == -1:
            ref = y
        if not torch.equal(y, ref):
            describe(i, -1, y, ref)
            raise RuntimeError('Eager INT4 W1 validation failed')
        g = torch.npu.NPUGraph()
        with torch.npu.graph(g, stream=stream):
            out = run(i)
        graphs[i] = g, out
    print('captured', len(graphs), flush=True)
    times = {k: [] for k in graphs}
    order = list(times)
    for j in range(-5, 32):
        change(j)
        rng.shuffle(order)
        events = {}
        for i in order:
            a,b = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
            a.record()
            graphs[i][0].replay()
            b.record()
            events[i] = a,b
        stream.synchronize()
        if j < 0:
            continue
        ref = torch.stack(graphs[-1][1]).cpu()
        assert torch.isfinite(ref).all()
        for i in order:
            a,b = events[i]
            times[i].append(round(a.elapsed_time(b)*25,6))
            if i != -1 and j in (0, 8, 16, 24, 31):
                y = torch.stack(graphs[i][1]).cpu()
                if not torch.equal(y, ref):
                    describe(i, j, y, ref)
                    raise RuntimeError('Graph INT4 W1 validation failed')
    for i,v in times.items():
        print(json.dumps(dict(mode=i, seed=seed, checked=5*ref.numel(), median=st.median(v),
                              mean=st.mean(v), us=v)), flush=True)


if __name__ == '__main__':
    assert __debug__
    torch.npu.set_device(0)
    torch.npu.config.allow_internal_format = True
    s = torch.npu.Stream()
    s.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(s):
        bench(s)
