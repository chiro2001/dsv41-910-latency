"""Use the worker's logical W1=576 and physical W2 K=320 in the TP8 replay."""

import torch

from moe.fast_moe import _w4
from nz8 import NZ8
from nz8screen import routed
from nzcheck import native
import tprun


def weights(e, gen):
    return _w4(e, 5120, 576, gen.device, gen), tprun._w4(e, 320, 5120, gen.device, gen)


class Local:
    def __init__(self, stream, kind):
        assert kind in (0, 1, 2)
        self.kind = kind
        self.fused = NZ8(stream) if kind == 2 else None

    def __call__(self, up, down, x, ids, p, bits=None, sx=None):
        if self.kind == 0 or x.size(0) == 5:
            return native(up, down, x, ids, p)[0]
        assert x.shape == (6, 5120) and ids.shape == p.shape == (6, 6)
        assert p.dtype == torch.float32 and ids.dtype == torch.int32 and down[0].shape[1] == 320
        if self.kind == 1:
            return routed(up, down, x, ids, p, (1, 2, 3))
        # Reuse the split INT4 input written by the gate in the replay.
        op = self.fused
        assert bits.shape == x.shape and bits.dtype == torch.int8 and sx.numel() == 6
        assert torch.npu.current_stream().npu_stream == op.stream
        raw = x.new_empty((72, 576), dtype=torch.float16)
        mid = bits.new_empty((36, 320))
        sm = sx.new_empty(36)
        op.up(op.stream, *(v.data_ptr() for v in (bits, ids, up[0], up[1], raw)), 2)
        op.act(op.stream, *(v.data_ptr() for v in (raw, ids, up[2], sx, mid, sm)))
        ops = torch.ops.lxr_nz8
        y = ops.down(mid, ids, *down[:2], 3)
        return ops.combine(y, down[2], sm, ids, p)
