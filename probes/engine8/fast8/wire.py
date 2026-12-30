"""Capture three fixed BF16 TP AllGather layouts in the A3 dummy engine."""

from collections import Counter
from pathlib import Path

import torch


def install(tp, table, rank, states, errors, audit):
    original = tp.all_gather
    torch.ops.load_library(str(Path(__file__).resolve().parent / 'gather/entry.so'))
    flags = torch.zeros_like(states)
    counters = torch.zeros(2, device=table.device, dtype=torch.int64)
    layouts = {((6, 3712), 0): 'engram', ((6, 640), 1): 'projection',
               ((5, 16160), 1): 'logits'}
    captures = Counter()

    def collect(input_, dim=-1):
        x = input_
        if (not torch.npu.is_current_stream_capturing() or x.ndim != 2 or
                not -2 <= dim < 2 or x.dtype != torch.bfloat16 or
                x.device != table.device or not x.is_contiguous() or x.data_ptr() % 32):
            return original(input_, dim=dim)
        axis = dim % 2
        layout = layouts.get((tuple(x.shape), axis))
        if layout is None:
            return original(input_, dim=dim)
        shape = list(x.shape)
        shape[axis] *= 8
        out = torch.empty(shape, dtype=x.dtype, device=x.device)
        torch.ops.lxwire.run(x, out, table, flags, rank, x.shape[0] if axis else 1)
        captures[layout] += 1
        if audit:
            ref = original(input_, dim=dim)
            assert out.shape == ref.shape and out.dtype == ref.dtype
            diff = ref.contiguous().view(torch.int16) != out.view(torch.int16)
            counters[0].add_(diff.long().sum())
            counters[1].add_(1)
        return out

    def evidence():
        diff, calls = counters.cpu().tolist()
        failed = errors(flags)
        assert captures == {'engram': 6, 'projection': 1, 'logits': 1}
        assert not diff and not failed and (calls > 0 if audit else calls == 0)
        return dict(captures=dict(captures), diff=diff, calls=calls, errors=failed)

    def close():
        tp.all_gather = original

    tp.all_gather = collect
    return evidence, close
