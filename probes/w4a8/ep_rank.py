"""One-DIE proxy for EP owners. Dense and shared dimensions remain TP8."""
from pathlib import Path
import numpy as np


def busiest(raw, experts, ep, dest=None):
    """Contiguous ownership, ties broken by slot count and then lowest owner."""
    assert ep in (4, 8) and experts in (384, 128)
    cap = experts // ep
    x = raw.astype(np.int32)
    assert x.min() >= 0 and x.max() < experts
    sorted_ids = np.sort(x, axis=-1)
    first = np.diff(sorted_ids, axis=-1, prepend=-1) != 0
    group = sorted_ids[..., None] // cap == np.arange(ep)
    slots = group.sum(-2)
    distinct = (group & first[..., None]).sum(-2)
    owner = (distinct * 64 + slots).argmax(-1)
    local = np.where(x // cap == owner[..., None], x % cap, cap)
    if dest is not None:
        # Rotate the contiguous owner blocks, preserving slot order, repeated
        # IDs, and all remote routes. Only the owner assignment has changed.
        if not 0 <= dest < ep:
            raise ValueError('Invalid destination owner')
        rotated = ((x + (dest-owner[..., None])*cap) % experts).astype(np.int32)
        assert np.array_equal(np.where(rotated//cap == dest, rotated%cap, cap), local)
        return rotated, distinct.max(-1), (local < cap).sum(-1)
    return local.astype(np.int32), distinct.max(-1), (local < cap).sum(-1)


def setup(ep):
    import torch
    from moe.fast_moe import _w4
    for lib in ['epbuild/a3build/liblx_a3_moe.so', 'epbuild/a3build/liblx_a3_candidate.so',
                ('epbuild' if ep == 4 else 'build') + '/a3streambuild/liblx_a3_stream.so']:
        torch.ops.load_library(str(Path(lib).resolve()))
    width = 2304 * ep // 8

    def weights(e, gen):
        return (_w4(e//ep, 5120, width*2, gen.device, gen),
                _w4(e//ep, width, 5120, gen.device, gen))

    # The split dispatcher must rewrite the whole tag array, even if no
    # locally owned pair is present. Compare against the full local path.
    for t, k, e in [(6,6,384), (5,3,128)]:
        cap = e // ep
        x = torch.randn(t, 5120, device='npu', dtype=torch.bfloat16)
        for take in (t*k, 0, 1, t*k//2, 3):
            labels = np.arange(t*k, dtype=np.int32) % min(7, cap)
            labels[np.random.default_rng(take).permutation(t*k)[take:]] = cap
            ids = torch.tensor(labels.reshape(t,k), device='npu')
            bits, idx, tags, sx = torch.ops.lx_ep_rank.dispatch(x, ids, 0, cap, True)
            full = torch.ops.lx_a3_moe.dispatch(x, ids, 0, e, True)
            assert torch.equal(bits[:take], full[0][:take])
            assert torch.equal(sx[:take], full[3][:take])
            check_meta(labels, cap, idx.cpu(), tags.cpu())
    print('dispatch checks passed', ep, flush=True)
    return weights


def check_meta(labels, cap, idx, tags):
    flat = np.asarray(labels).reshape(-1)
    n = (flat < cap).sum()
    order = np.argsort(flat, kind='stable')[:n]
    inverse = np.full(len(flat), -1, dtype=np.int32)
    inverse[order] = np.arange(n)
    live = flat[order]
    expected = np.full_like(inverse, -1)
    expected[:n] = live * 256 + np.bincount(live, minlength=cap)[live]
    assert np.array_equal(idx, inverse) and np.array_equal(tags, expected)
    return int(n)
