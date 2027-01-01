"""Batch replay for a fixed-row local expert kernel, without changing expert weights.

Use on detached diagnostic captures only. The callable is a local computation on
one tile. It must not dispatch requests or perform cross-rank collectives.
"""

DIMS = {48: (6, 6), 16: (5, 3)}
WIDTH = 5120
ALIGN = 32


def plan(local_experts, rows):
    if local_experts not in DIMS:
        raise ValueError('unexpected expert count')
    tile, topk = DIMS[local_experts]
    batches, tail = divmod(rows, tile)
    if tail or batches not in (1, 2, 4, 8):
        raise ValueError('expected whole target or draft tiles')
    # Both packed route arrays are 32-bit. Consecutive 6x6 ID views would
    # advance by 144 bytes, putting every other tile off the 32-byte boundary.
    stride = ((tile * topk * 4 + ALIGN - 1) // ALIGN) * (ALIGN // 4)
    return batches, tile, topk, stride


def replay(x, labels, prob, local_experts, local_op):
    """Dispatch contiguous row slices in original order. Preserve every routing row."""
    import torch

    with torch.inference_mode():
        b, t, k, pitch = plan(local_experts, x.shape[0])
        if (x.shape != (b * t, WIDTH) or x.dtype != torch.bfloat16
                or labels.shape != (b * t, k) or prob.shape != labels.shape
                or labels.dtype not in (torch.int32, torch.int64)
                or prob.dtype not in (torch.float32, torch.bfloat16)
                or x.device != labels.device or prob.device != x.device):
            raise ValueError('unexpected input layout')
        if not x.is_contiguous() or x.data_ptr() % ALIGN:
            x = x.clone(memory_format=torch.contiguous_format)

        def aligned_routes(rows, dtype):
            if b == 1 and rows.dtype == dtype and rows.is_contiguous() and rows.data_ptr() % ALIGN == 0:
                return rows.view(1, t, k)
            data = torch.empty((b, pitch), dtype=dtype, device=x.device)
            view = data[:, :t * k].view(b, t, k)
            view.copy_(rows.reshape(b, t, k))
            return view

        ids = aligned_routes(labels, torch.int32)
        weights = aligned_routes(prob, torch.float32)
        out = []
        for j, hidden in enumerate(x.view(b, t, WIDTH)):
            q = (hidden, ids[j], weights[j])
            if any(tensor.data_ptr() % ALIGN or not tensor.is_contiguous() for tensor in q):
                raise ValueError('unaligned tile')
            y = local_op(*q)
            if y.shape != hidden.shape or y.dtype != x.dtype or y.device != x.device:
                raise ValueError('invalid local result')
            out.append(y)
        return out[0] if b == 1 else torch.cat(out, dim=0)
