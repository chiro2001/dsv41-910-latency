"""Two-stream TP8 probe. Capture the W8 branch and vary its join with routed W4."""
import ctypes as ct
from pathlib import Path
import sys
from types import SimpleNamespace

import torch

PROJECT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT))
from moe.fast_moe import _w8, load_custom
from runner import share8


class Shared:
    """Own the input, weights and last output of each stream until replay is over."""

    def __init__(self, lib, grid, rounds, modes, seed, serial):
        torch.npu.config.allow_internal_format = True
        load_custom()
        torch.ops.load_library(str(PROJECT / 'qkv/build/share8.so'))
        self.side = torch.npu.Stream()
        self.grid = grid
        self.modes = modes
        self.serial = serial
        self.lib = lib
        self.last = [None] * len(modes)
        self.up, self.down = (17, 5) if grid == 24 else (15, 7)
        gen = torch.Generator(device='npu').manual_seed(seed)
        self.nodes = []
        for _ in range(rounds):
            w, scale = _w8(5120, 576, 'npu', gen)
            v, out_scale = _w8(288, 5120, 'npu', gen)
            spec = SimpleNamespace(swiglu_limit=10., layer=SimpleNamespace(
                gate_up_proj=SimpleNamespace(weight_scale_fp32=scale.float())))
            q = torch.randint(-127, 128, (6, 5120), device='npu', dtype=torch.int8, generator=gen)
            sx = torch.full((6,), 0.015625, device='npu')
            self.nodes.append((q, sx, share8._pack(w, 32), spec, share8._pack(v, 256), out_scale))
        lib.run_up.argtypes = [ct.c_void_p] * 6
        lib.run_up.restype = None
        for fn in (lib.run_group, lib.run_resume, lib.run_front):
            fn.argtypes = lib.run_stack.argtypes
            fn.restype = None

    def change(self):
        self.nodes[-1][0].random_(-127, 128)
        self.nodes[-1][1].uniform_(.001, .09)

    def compute(self, j):
        q, sx, up, spec, down, scale = self.nodes[j]
        raw = torch.ops.lxr_share8.up(q, up, self.up)
        act, sm = share8._swiglu(spec, raw, sx)
        return torch.ops.lxr_share8.down(act, down, scale, sm, self.down, None)

    def check(self):
        # An independent replay on the parent catches stale side-stream results.
        expected = self.compute(-1).cpu()
        assert torch.isfinite(expected).all()
        for mode, actual in zip(self.modes, self.last, strict=True):
            assert torch.equal(expected, actual.cpu()), ('shared', mode)

    def issue(self, m, j, p, select=None):
        code = self.modes[m]
        parent = torch.npu.current_stream()
        stream = parent.npu_stream
        self.side.wait_stream(parent)
        with torch.npu.stream(self.side):
            value = self.compute(j)
        p[28] = value.data_ptr()
        if select is not None:
            # The engine can select Top6 while the shared expert is already running.
            select()
        if m in self.serial:
            parent.wait_stream(self.side)
        # Nothing before the join is allowed to read the shared result.
        if code < 40:
            self.lib.run_up(stream, p[32], p[26], p[34], p[35], p[37])
        elif code % 10 in (0, 4, 5):
            self.lib.run_front(stream, 6, 1, code + 100, p)
        if m not in self.serial:
            parent.wait_stream(self.side)
        if code < 40:
            self.lib.run_resume(stream, 6, 1, code + 100, p)
        elif code % 10 in (0, 4, 5):
            tail = (90 if self.grid == 24 else 80) + (1 if code % 10 == 4 else 4)
            self.lib.run_group(stream, 6, 1, tail + 100, p)
        else:
            self.lib.run_stack(stream, 6, 1, code + 100, p)
        # The next side allocation follows a wait on this parent stream.
        self.last[m] = value
