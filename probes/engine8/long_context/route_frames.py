"""Reconstruct diagnostic expert inputs from contiguous TP shards outside model execution."""
from expert_tiles import DIMS

WORLD = 8


def split(experts, sessions):
    if experts not in DIMS or sessions not in (1, 2, 4, 8):
        raise ValueError('unsupported expert group or graph size')
    tokens = DIMS[experts][0] * sessions
    local = (tokens + WORLD - 1) // WORLD
    return local, tuple(max(0, min(local, tokens - rank * local)) for rank in range(WORLD))


def batches(experts, local):
    candidates = [b for b in (1, 2, 4, 8) if split(experts, b)[0] == local]
    if len(candidates) != 1:
        raise ValueError('ambiguous or unknown local shape')
    return candidates[0]


def merge(parts, experts, sessions, masks=None):
    """Input order is TP rank order, each tensor is [layers, local_rows, ...]."""
    import torch

    width, counts = split(experts, sessions)
    layers = 40 if experts == 48 else 3
    if len(parts) != WORLD or any(t.shape[:2] != (layers, width) for t in parts):
        raise ValueError('wrong number or shape of local captures')
    if masks is not None:
        if len(masks) != WORLD:
            raise ValueError('missing rank masks')
        for mask, count in zip(masks, counts):
            valid = torch.arange(width, device='cpu') < count
            if (mask.shape != (layers, width)
                    or not torch.equal(mask.cpu().bool(), valid.expand(layers, -1))):
                raise ValueError('mask does not describe a complete batch')
    return torch.cat([p[:, :count] for p, count in zip(parts, counts)], dim=1)


def table():
    yield ('local_experts', 'sessions', 'total_rows', 'rows_per_rank',
           'padded_rows', *(f'valid_{i}' for i in range(WORLD)))
    for e in DIMS:
        for b in (1, 2, 4, 8):
            width, counts = split(e, b)
            yield e, b, sum(counts), width, WORLD * width - sum(counts), *counts


if __name__ == '__main__':
    import csv
    import sys

    csv.writer(sys.stdout, lineterminator='\n').writerows(table())
