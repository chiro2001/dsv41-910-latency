"""Optional 910C dummy T6 worker extension, used only by the migration probe."""
import ctypes as c
import os
from collections import Counter
from pathlib import Path


def install(assets, audit):
    import numpy as np
    import torch
    import torch.distributed as dist
    import ep8910
    import trace910
    from vllm.config import get_current_vllm_config
    from vllm.distributed import get_tp_group

    cfg = get_current_vllm_config()
    group = get_tp_group().device_group
    rank = dist.get_rank(group)
    peer = rank ^ 1
    assert (__debug__ and cfg.load_config.load_format == 'dummy'
            and cfg.scheduler_config.max_num_seqs == 1 and cfg.parallel_config.enable_expert_parallel
            and cfg.parallel_config.tensor_parallel_size == dist.get_world_size(group) == 8
            and rank == dist.get_rank() == torch.npu.current_device()
            and torch.npu.get_device_name(rank) == 'Ascend910_9382')
    table, mailbox, acl = trace910._ep_return
    assets = Path(assets)
    torch.ops.load_library(str(assets/'lib/entry.so'))
    choices = np.load(assets/'replicas.npy', allow_pickle=False)
    assert choices.shape == (40, 8, 3) and choices.dtype == np.int32
    assert choices.min() >= 0 and choices.max() < 48 and np.all(np.diff(np.sort(choices), axis=-1))
    layers, seen = {}, Counter()
    validate0, run0, fetch0 = ep8910.validate, ep8910._run, trace910.fetch
    up0, down0 = torch.ops.lxr_us17.up, torch.ops.lxr_ep8.down
    state = torch.zeros(5, dtype=torch.int32, device='npu')
    active, pending = [], []
    names = ('w13_weight', 'w2_weight', 'w13_weight_scale', 'w2_weight_scale', 'w13_scale_bias')

    def copy(dst, src, size):
        acl('aclrtMemcpy', c.c_void_p(dst), c.c_size_t(size), c.c_void_p(src), c.c_size_t(size), 3)

    @torch.inference_mode()
    def validate(method, layer):
        result = validate0(method, layer)
        if id(layer) not in ep8910._validated or ep8910._validated[id(layer)][0] != 48:
            return result
        assert id(layer) not in layers and ep8910._layout(layer, 48)
        j = len(layers)
        assert j < 40 and layer.moe_config.ep_rank == rank
        source = [getattr(layer, name) for name in names]
        size = [t.numel()*t.element_size()//48 for t in source]
        assert all(n and n%32 == 0 for n in size)
        dims = ((3, size[0]), (3, size[1]), (51, 4608), (51, 5120), (51, 4608))
        dst = [torch.empty(shape, dtype=torch.int8 if k < 2 else source[k].dtype, device='npu')
               for k, shape in enumerate(dims)]
        width = sum(size)
        one = torch.empty(width, dtype=torch.int8, device='npu')
        all_slots = torch.empty(8*width, dtype=torch.int8, device='npu')
        torch.npu.synchronize()
        for k in range(2, 5):
            copy(dst[k].data_ptr(), source[k].data_ptr(), 48*size[k])
        for slot, selected in enumerate(choices[j, rank]):
            pos = 0
            for t, n in zip(source, size, strict=True):
                copy(one.data_ptr()+pos, t.data_ptr()+int(selected)*n, n)
                pos += n
            dist.all_gather_into_tensor(all_slots, one, group=group)
            torch.npu.synchronize()
            pos = peer*width
            for k, (t, n) in enumerate(zip(dst, size, strict=True)):
                copy(t.data_ptr()+n*(slot if k < 2 else 48+slot), all_slots.data_ptr()+pos, n)
                pos += n
        key = [sum(int(e)<<(8*i) for i, e in enumerate(choices[j, owner])) for owner in (rank & ~1, rank | 1)]
        params = torch.tensor([0, 0, 0, rank, *key, rank//2, rank%2], dtype=torch.int32, device='npu')
        layers[id(layer)] = (j, dst+[params, table])
        if not rank and j in (0, 39):
            print('ONLINE_BACKUP_READY', j, width, flush=True)
        return result

    def run(layer, x, ids, p, e, r, record):
        if e != 48 or not torch.npu.is_current_stream_capturing():
            return run0(layer, x, ids, p, e, r, record)
        assert not active and not pending and r == rank
        active.append(layer)
        try:
            result = run0(layer, x, ids, p, e, r, record)
            assert not pending
            return result
        finally:
            active.pop()

    def up(q, s, ids, w, sc, bias, *args):
        if not active:
            return up0(q, s, ids, w, sc, bias, *args)
        layer = active[0]
        j, constants = layers[id(layer)]
        assert not pending and torch.npu.is_current_stream_capturing()
        assert args == (48*rank, 128, 6, 8, 24, 0)
        assert all(t.data_ptr() == getattr(layer, name).data_ptr() for name,t in
                   zip(('w13_weight', 'w13_weight_scale', 'w13_scale_bias'), (w, sc, bias), strict=True))
        result = torch.ops.lxr_migrate.apply([q, s, ids, w, layer.w2_weight, *constants], j)
        ref = up0(q, s, ids, w, sc, bias, *args) if audit else None
        seen[j] += 1
        pending.append((result, ref))
        return tuple(result[:4])

    def down(mid, tags, dw, ds, *args):
        if not pending:
            return down0(mid, tags, dw, ds, *args)
        result, ref = pending.pop()
        assert mid.data_ptr() == result[0].data_ptr() and tags.data_ptr() == result[3].data_ptr()
        assert dw.data_ptr() == active[0].w2_weight.data_ptr() and ds.data_ptr() == active[0].w2_weight_scale.data_ptr()
        if audit:
            def align(v, raw):
                i = v[2].clamp(0, 35).long()
                t = v[3].index_select(0, i)
                valid = (v[2] >= 0) & (v[2] < 36) & (t >= 0) & (t < 48*256)
                scale = v[1].view(torch.int32).index_select(0, i)
                data = raw.view(36, 10240).index_select(0, i).view(torch.int16)
                return valid, t & ~128, scale, data
            x = align(result, result[4])
            y = align(ref, down0(ref[0], ref[3], dw, ds, *args))
            state[0].add_(1)
            state[1].add_((x[0] != y[0]).any().int())
            for k in range(1, 4):
                mask = y[0] if k < 3 else y[0][:, None]
                state[k+1].add_(((x[k] != y[k]) & mask).any().int())
        return result[4]

    clock_dir = os.getenv('EP_RETURN_CLOCK_DIR')
    previous = 0

    def fetch(*args, **kwargs):
        nonlocal previous
        ret = fetch0(*args, **kwargs)
        assert not pending and not active and len(seen) == len(layers) == 40 and set(seen.values()) == {3}
        counters = torch.empty((40, 32, 32), dtype=torch.int32, device='cpu')
        acl('aclrtMemcpy', c.c_void_p(counters.data_ptr()), c.c_size_t(counters.nbytes),
            c.c_void_p(mailbox+40*262144), c.c_size_t(counters.nbytes), 2)
        gen = int(counters[0, 0, 0])
        assert gen > 0 and (counters[:, :4, 0] == gen).all() and not counters[:, 4:].any()
        assert not counters[:, :4, 1].any() and not counters[:, :4, 3:].any()
        if clock_dir and previous < 256:
            # Diagnostic dump, outside timed graph execution.
            ring = np.empty((64, 40, 4, 16), dtype=np.int64)
            acl('aclrtMemcpy', c.c_void_p(ring.ctypes.data), c.c_size_t(ring.nbytes),
                c.c_void_p(mailbox+40*262144+counters.nbytes), c.c_size_t(ring.nbytes), 2)
            times = np.arange(max(previous, gen-64), gen)
            sample = ring[times%64]
            assert len(times) and np.all(sample[..., 7] == (times+1)[:, None, None])
            with (Path(clock_dir)/f'ep-return-{rank}-{gen}.npy').open('xb') as f:
                np.save(f, sample, allow_pickle=False)
            previous = gen
        values = state.cpu().tolist()
        assert not any(values[1:]) and values[0] == (gen*40 if audit else 0), (values, gen)
        ret['hooks']['migration'] = dict(layers=len(layers), calls=values[0], errors=values[1:],
                                         epochs=gen, rows=counters[:, 0, 2].tolist())
        return ret

    ep8910.validate = validate
    ep8910._run = run
    torch.ops.lxr_us17.up = up
    torch.ops.lxr_ep8.down = down
    trace910.fetch = fetch
