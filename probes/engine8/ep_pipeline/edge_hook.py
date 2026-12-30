"""Extend route_hook on the single-request dummy eight-rank pipeline only."""
from collections import Counter
import hashlib
from pathlib import Path

REUSE = sorted(set(range(2, 40)) - {2, 8, 14, 20, 24, 28, 32, 36})


def install(directory, output):
    import os
    import torch
    import trace910
    from vllm.config import get_current_vllm_config
    cfg = get_current_vllm_config()
    assert __debug__ and cfg.load_config.load_format == 'dummy' and cfg.scheduler_config.max_num_seqs == 1
    assert cfg.parallel_config.tensor_parallel_size == 8 and cfg.parallel_config.enable_expert_parallel
    assert os.getenv("DSV41_FAST8_SCHEDULE") == "pipeline" and os.getenv("DSV41_FAST8") == "on"
    assert torch.npu.get_device_name(torch.npu.current_device()) == 'Ascend910_9382'
    for op in ('merge', 'join'):
        torch.ops.load_library(str((Path(directory)/f'{op}_op.so').resolve(strict=True)))
    path = Path(output).resolve(strict=True)
    # Each ring belongs to a producer layer. Slots 24..63 record its consumer.
    ring = torch.zeros((40, 65, 64, 16), device='npu', dtype=torch.int64)
    tags, joins, fetch0 = Counter(), Counter(), trace910.fetch
    index, last = 0, None

    def merge(*args):
        nonlocal index, last
        assert torch.npu.is_current_stream_capturing()
        last = index % 40
        index += 1
        tags[last] += 1
        return torch.ops.lx_edge.combine(*args, ring[last])

    def join(*args):
        assert torch.npu.is_current_stream_capturing() and last is not None and last+1 in REUSE
        joins[last+1] += 1
        assert joins[last+1] == tags[last]
        return torch.ops.lx_edge_join.run(*args, ring[last])

    def fetch(*args, **kw):
        import numpy as np
        result = fetch0(*args, **kw)
        hooks = result['hooks']
        layers, captures = hooks['clock_capture']
        assert layers == len(tags) == 40 and index == captures and sorted(joins) == REUSE
        assert all(j*40 == captures for j in (*tags.values(), *joins.values()))
        hooks['edge_capture'] = [index, sum(joins.values())]
        if 'clock73' not in hooks:
            return result
        start, end, _ = hooks['clock73']
        arr = ring.cpu().numpy()
        expected = np.zeros((40, 64), dtype=bool)
        expected[:, :24] = True
        expected[np.array(REUSE)-1, 24:] = True
        if not np.array_equal(arr[:, 0, :, 0], expected*end):
            raise ValueError("Missing or extra lane")
        frames = arr[:, 1+np.arange(start, end)%64].copy()
        assert np.array_equal(frames[..., 0], expected[:, None, :]*np.arange(start+1, end+1)[None, :, None])
        assert np.all(frames[..., 1] > 0, where=expected[:, None, :])
        assert not np.any(frames[:, :, :24, 15] > 6)
        raw = frames.tobytes()
        with (path/f"edge_{result['rank']}_{start}_{end}.bin").open('xb') as f:
            f.write(raw)
        hooks['edge_clock'] = [start, end, hashlib.sha256(raw).hexdigest()]
        return result

    torch.ops.lxhop.combine = merge
    torch.ops.lx147.run = join
    trace910.fetch = fetch
