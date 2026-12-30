"""Record Gate and shared expert endpoints alongside the route and reduce clocks."""
from collections import Counter
import hashlib
from pathlib import Path


def install(directory, output):
    import numpy as np
    import torch
    import trace910
    import branch_route
    import edge_hook

    lib, dst = Path(directory), Path(output)
    branch_route.install(lib/'route_op.so', dst)
    edge_hook.install(lib, dst)
    for name in ('gate', 'upper', 'lower'):
        torch.ops.load_library(str((lib/f'{name}_op.so').resolve(strict=True)))
    ring = torch.zeros((40, 65, 72, 16), device='npu', dtype=torch.int64)
    old_up, old_down = torch.ops.lxr_share8.up, torch.ops.lxr_d84.down
    old_gate, fetch0 = torch.ops.lxr_gq24.serve, trace910.fetch
    counts = Counter()

    def record(name):
        assert torch.npu.is_current_stream_capturing()
        i = counts[name]
        counts[name] += 1
        if name == 'gate':
            assert counts['up'] == counts['down'] == i
        elif name == 'up':
            assert counts['gate'] == i+1 and counts['down'] == i
        else:
            assert counts['gate'] == counts['up'] == i+1
        return ring[i%40]

    def gate(*args):
        if args[0][0].size(0) != 6 or not torch.npu.is_current_stream_capturing():
            return old_gate(*args)
        return torch.ops.lxr_mark_gate.serve(*args, record('gate'))

    def upper(x, w, mode):
        if x.size(0) != 6 or not torch.npu.is_current_stream_capturing():
            return old_up(x, w, mode)
        assert mode == 17
        return torch.ops.lxr_mark_upper.up(x, w, mode, record('up'))

    def lower(x, w, ws, xs, mode):
        if x.size(0) != 6 or not torch.npu.is_current_stream_capturing():
            return old_down(x, w, ws, xs, mode)
        assert mode == 4
        return torch.ops.lxr_mark_lower.down(x, w, ws, xs, mode, record('down'))

    def fetch(*args, **kwargs):
        result = fetch0(*args, **kwargs)
        hooks = result['hooks']
        assert counts == dict(gate=120, up=120, down=120)
        if 'clock73' not in hooks:
            return result
        start, end, _ = hooks['clock73']
        a = ring.cpu().numpy()
        assert (a[:, 0, :, 0] == end).all()
        frames = a[:, 1+np.arange(start,end)%64, :, :5].copy()
        assert np.all(frames[..., 0] == np.arange(start+1,end+1)[None,:,None])
        assert np.all(frames[..., 1] > 0) and np.all(frames[..., 4] >= frames[..., 1])
        raw = frames.tobytes()
        with (dst/f"branch_{result['rank']}_{start}_{end}.bin").open('xb') as f:
            f.write(raw)
        hooks['branch_clock'] = [start, end, hashlib.sha256(raw).hexdigest()]
        return result

    torch.ops.lxr_gq24.serve = gate
    torch.ops.lxr_share8.up = upper
    torch.ops.lxr_d84.down = lower
    trace910.fetch = fetch
