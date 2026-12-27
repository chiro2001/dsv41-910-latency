"""Captured single-launch expert path, tested against the two-stream schedule."""

import ctypes as ct
import torch
from shared import Shared
from check_inline import gate_ref, select_ref


class Joint(Shared):
    def __init__(self, lib, grid, rounds, modes, seed, route):
        super().__init__(lib, grid, rounds, modes, seed, ())
        self.route = route
        lib.run_inline.argtypes = lib.run_stack.argtypes
        lib.run_inline.restype = None
        self.buffers = []
        self.gates = []
        self.outputs = [None] * len(modes)

        def alloc(*shape, dtype=torch.int32):
            return torch.empty(*shape, device="npu", dtype=dtype)

        if route:
            for _ in range(rounds):
                x = alloc(6, 5120, dtype=torch.bfloat16).normal_()
                w = alloc(384, 5120, dtype=torch.bfloat16).normal_(std=0.01)
                pack = w.view(12, 32, 320, 16).transpose(1, 2).contiguous()
                bias = alloc(384, dtype=torch.float32).normal_(std=0.03)
                self.gates.append((x, w, pack, bias))
        for _ in modes:
            self.buffers.append(
                [
                    alloc(6, 576),
                    alloc(6, 5120),
                    alloc(6, 288, dtype=torch.int8),
                    alloc(6, dtype=torch.float32),
                    alloc(6, 5120, dtype=torch.bfloat16),
                    alloc(6, 384, dtype=torch.float32),
                    alloc(6, 6),
                    alloc(6, 6, dtype=torch.float32),
                ]
            )

    def change(self):
        super().change()
        if self.route:
            self.gates[-1][0].normal_()

    def check(self):
        super().check()
        if self.route:
            x, w, _, bias = self.gates[-1]
            gold = gate_ref(x, w, bias)
            for mode, bundle in zip(self.modes, self.outputs, strict=True):
                for i, (ref, actual) in enumerate(zip(gold, bundle, strict=True)):
                    assert torch.equal(ref.cpu().view(torch.uint8), actual.cpu().view(torch.uint8)), (mode, i)

    def issue(self, m, j, p):
        mode = self.modes[m]
        if self.route:
            x, w, packed, bias = self.gates[j]
        if mode >= 20:
            select = None
            if self.route:
                logits = torch.mm(x, w.t(), out_dtype=torch.float32)

                def select():
                    self.outputs[m] = select_ref(logits, bias)
                    p[26], p[27] = (z.data_ptr() for z in self.outputs[m][1:])

            super().issue(m, j, p, select)
            return
        q, sx, up, spec, down, sd = self.nodes[j]
        buf = self.buffers[m]
        ws = spec.layer.gate_up_proj.weight_scale_fp32
        params = list(p[:38]) + [x.data_ptr() for x in (q, sx, up, ws, down, sd, *buf[:4])]
        self.last[m] = buf[4]
        params[28] = buf[4].data_ptr()
        if self.route:
            self.outputs[m] = buf[5:]
            params[26], params[27] = buf[6].data_ptr(), buf[7].data_ptr()
            params.extend(x.data_ptr() for x in (x, packed, buf[5], bias))
        pointers = (ct.c_void_p * len(params))(*params)
        self.lib.run_inline(torch.npu.current_stream().npu_stream, 6, 1, 100 + mode, pointers)
