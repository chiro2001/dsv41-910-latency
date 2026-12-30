"""Diagnostic only. Call once in the dummy worker after bitmap and fast8 install."""
from collections import Counter
import hashlib
from pathlib import Path


def install(library, output):
    import torch
    import ep8910
    import trace910
    from vllm.config import get_current_vllm_config
    cfg = get_current_vllm_config()
    if not (__debug__ and cfg.load_config.load_format == 'dummy' and cfg.scheduler_config.max_num_seqs == 1
            and cfg.parallel_config.tensor_parallel_size == 8 and cfg.parallel_config.enable_expert_parallel
            and torch.npu.get_device_limit(torch.npu.current_device())["cube_core_num"] == 24
            and '910_93' in torch.npu.get_device_name(torch.npu.current_device())):
        raise RuntimeError("Requires the 24C 910C eight-rank dummy BS1 EP8 worker")
    path = Path(output).resolve(strict=True)
    torch.ops.load_library(str(Path(library).resolve(strict=True)))
    ring = torch.zeros((40, 65, 74, 16), dtype=torch.int64, device="npu")
    indices, emitted = {}, 0
    original, fetch0, down0 = ep8910._run, trace910.fetch, torch.ops.lxr_ep8.down
    up0 = torch.ops.lxr_us17.up
    counts, active, pending = Counter(), [], []

    def run(layer, x, ids, p, e, rank, record):
        if e != 48 or not torch.npu.is_current_stream_capturing():
            return original(layer, x, ids, p, e, rank, record)
        assert not active and not pending
        active.append(layer)
        try:
            result = original(layer, x, ids, p, e, rank, record)
            assert not pending
            return result
        finally:
            active.pop()

    def up(q, s, ids, w, sc, bias, *args):
        if not active:
            return up0(q, s, ids, w, sc, bias, *args)
        layer = active[0]
        assert not pending and w.data_ptr() == layer.w13_weight.data_ptr()
        idx = indices.setdefault(id(layer), len(indices))
        assert idx < 40 and torch.npu.is_current_stream_capturing()
        v = torch.ops.lxr_ep_clock.up(q, s, ids, w, sc, bias, *args, layer.w2_weight,
                                      layer.w2_weight_scale, ring[idx])
        pending.append(v)
        counts[idx] += 1
        return tuple(v[:4])

    def down(mid, tags, dw, ds, *args):
        if not pending:
            return down0(mid, tags, dw, ds, *args)
        v = pending.pop()
        assert v[0].data_ptr() == mid.data_ptr() and v[3].data_ptr() == tags.data_ptr()
        assert dw.data_ptr() == active[0].w2_weight.data_ptr() and ds.data_ptr() == active[0].w2_weight_scale.data_ptr()
        return v[4]

    def fetch(*args, **kwargs):
        import numpy as np
        nonlocal emitted
        result = fetch0(*args, **kwargs)
        assert not active and not pending and len(counts) == 40 and len(set(counts.values())) == 1
        data = ring.cpu().numpy()
        totals = data[:, 0, :, 0]
        assert (totals == totals[0, 0]).all()
        end = int(totals[0, 0])
        start = max(end-64, emitted)
        assert end >= start
        if end > start:
            info = data[:, 1+np.arange(start, end)%64, :, :6].copy()
            assert np.all(info[:, :, :, 0] == np.arange(start+1, end+1)[None, :, None])
            assert np.all(info[..., 1] > 0) and np.all(np.diff(info[..., 1:5], axis=-1) >= 0)
            assert np.all((info[:, :, 0, 5] >= 0) & (info[:, :, 0, 5] < 2**48))
            payload = info.tobytes()
            with (path/f"clock_{result['rank']}_{start}_{end}.bin").open("xb") as f:
                f.write(payload)
            result['hooks']['clock73'] = [start, end, hashlib.sha256(payload).hexdigest()]
        emitted = end
        result['hooks']['clock_capture'] = [len(counts), sum(counts.values())]
        return result

    ep8910._run = run
    torch.ops.lxr_us17.up, torch.ops.lxr_ep8.down = up, down
    trace910.fetch = fetch
