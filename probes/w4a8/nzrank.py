"""Use the worker's logical W1=576 and physical W2 K=320 in the TP8 replay."""

import torch

from moe.fast_moe import _w4
from nz8 import NZ8, pointers
from nz8screen import routed
from nzcheck import native
import tprun


def weights(e, gen):
    return _w4(e, 5120, 576, gen.device, gen), tprun._w4(e, 320, 5120, gen.device, gen)


class Local:
    def __init__(self, stream, kind):
        assert kind in range(6)
        self.kind = kind
        self.end = kind in (4, 5)
        self.fused = NZ8(stream) if kind in (2, 4, 5) else None
        self.draft = None
        if kind >= 3:
            from nz5 import Draft
            self.draft = Draft(stream, 1, 6, 3)

    def __call__(self, up, down, x, ids, p, bits=None, sx=None):
        if x.size(0) == 5 and self.draft:
            return self.draft(up, down, x, ids, p)
        if self.kind == 0 or x.size(0) == 5:
            return native(up, down, x, ids, p)[0]
        assert x.shape == (6, 5120) and ids.shape == p.shape == (6, 6)
        assert p.dtype == torch.float32 and ids.dtype == torch.int32 and down[0].shape[1] == 320
        if self.kind in (1, 3):
            return routed(up, down, x, ids, p, (1, 2, 3))
        # Reuse the split INT4 input written by the gate in the replay.
        op = self.fused
        if self.kind == 4:
            ops = torch.ops.lxr_nz8
            mid, sm = ops.up(x, ids, *up, 1, 2)
            return ops.down(mid, ids, *down[:2], 3), sm
        assert bits.shape == x.shape and bits.dtype == torch.int8 and sx.numel() == 6
        assert torch.npu.current_stream().npu_stream == op.stream
        raw = x.new_empty((72, 576), dtype=torch.float16)
        mid = bits.new_empty((36, 320))
        sm = sx.new_empty(36)
        op.up(op.stream, *(v.data_ptr() for v in (bits, ids, up[0], up[1], raw)), 2)
        op.act(op.stream, *(v.data_ptr() for v in (raw, ids, up[2], sx, mid, sm)))
        ops = torch.ops.lxr_nz8
        y = ops.down(mid, ids, *down[:2], 3)
        if self.end:
            return y, sm
        return ops.combine(y, down[2], sm, ids, p)

    def finish(self, pair, bias, ids, scores, shared):
        raw, sm = pair
        result = torch.empty_like(shared)
        self.fused.end(self.fused.stream, 20, pointers(raw, bias, sm, ids, scores, shared, result))
        return raw, result
