"""Synthetic long-position checks for two native index postprocessing operations.

In a loaded worker call check_device(rank) on the worker's current device.
The host reference and validate_addresses() need only the Python standard library.
"""
from random import Random
from geometry import BASE, PAIR, BLOCK, SOURCES

TOPK = 512
STEPS = (0, 1, 2, 3, 4, 5)


def reference(row, position, ratio):
    """Preserve duplicates. Ignore padding, future rows and unfinished pairs."""
    if ratio not in (1, 2) or position < -1:
        raise ValueError('invalid position or ratio')
    visible = (position + 1) // ratio
    active = sorted(v for v in row if 0 <= v < visible)
    return active + [-1] * (len(row) - len(active)), len(active)


def examples(length, batch, ratio, rank):
    if batch not in (1, 2, 4, 8) or length > (1 << 20) or length < 512:
        raise ValueError('invalid length or batch')
    rng = Random(length * 64 + 8 * rank + batch)
    rows, positions, physical = [], [], []
    for request in range(batch):
        boundary = length - 128 * ((request + rank) % 4)
        for k in STEPS:
            pos = boundary + k - 3
            if pos >= 1 << 20:
                pos = -1
            visible = (pos + 1) // ratio
            row = [-1, 0, 1, 63, 64, 127, 128, visible - 1, visible,
                   visible + 1, 65535, 65536, (1 << 31) - 1, visible - 1]
            row.extend(rng.randrange(max(1, visible)) for _ in range(TOPK - len(row)))
            rng.shuffle(row)
            rows.append(row)
            positions.append(pos)
            page = (40273 - request * 4097 - k // 3) if pos >= 0 else -1
            physical.append(page * BLOCK + pos % BLOCK if pos >= 0 else -1)
    return rows, positions, physical


def validate_addresses(layout, blocks):
    """Check logical-to-physical byte addressing for the four long KV sources."""
    layout.check()
    if blocks < 2:
        raise ValueError('need a nonzero last block')
    highest = 0
    for group, name, slot, offset, size in layout.views():
        if group != 'long':
            continue
        ratio = SOURCES[layout.order[slot]]
        stride = layout.strides[slot]
        rows = BLOCK // ratio
        row_bytes = 1024 if name.startswith('kv') else 130
        if size != rows * row_bytes:
            raise ValueError('unexpected component size')
        # Index data and scales are separate planes in each physical page.
        planes = [(0, 1024)] if row_bytes == 1024 else [(0, 128), (128 * rows, 2)]
        for block in {0, 1, blocks // 2, blocks - 1}:
            begin = blocks * sum(layout.strides[:slot]) + block * stride
            for lane in (0, rows - 1):
                for plane, width in planes:
                    end = begin + offset + plane + (lane + 1) * width
                    if end > begin + stride or end > layout.pages * blocks:
                        raise ValueError('page overrun')
                    highest = max(highest, end - 1)
    return highest


def check_device(rank):
    """Run after measured requests. Copies no model data and changes no live pages."""
    import torch
    from vllm_ascend.attention.dsa_v41 import compressed_slot_mapping
    from vllm_ascend.ops.triton.prepare_indexer_indices import prepare_indexer_indices

    report = []
    for length in (8192, 131072, 262144, 524288, 1048576):
        for batch in (1, 2, 4, 8):
            for ratio in (1, 2):
                rows, pos, slots = examples(length, batch, ratio, rank)
                want, counts = zip(*(reference(r, p, ratio) for r, p in zip(rows, pos)))
                mapped = [v // ratio if v >= 0 and (v + 1) % ratio == 0 else -1 for v in slots]
                selected = torch.tensor(rows, dtype=torch.int32, device='npu')
                positions = torch.tensor(pos, dtype=torch.int64, device='npu')
                source = torch.tensor(slots, dtype=torch.int64, device='npu')
                output = torch.full_like(selected, -2)
                lengths = torch.full((len(pos), 1), -2, dtype=torch.int32, device='npu')
                actual = prepare_indexer_indices(selected, positions, ratio,
                                                 indices_output=output, lengths_output=lengths)
                flat = compressed_slot_mapping(source, ratio)
                if (actual.data_ptr() != output.data_ptr()
                        or actual.cpu().tolist() != list(want)
                        or lengths.flatten().cpu().tolist() != list(counts)
                        or flat.cpu().tolist() != mapped):
                    raise ValueError(f'index mismatch in {length}/{batch}/{ratio} on rank {rank}')
                report.append((length, batch, ratio, len(rows), sum(counts)))
    return dict(rank=rank, checks=report)


def host_totals():
    """Recount the synthetic input to compare with rank-reported valid lengths."""
    yield ('input', 'sessions', 'ratio', 'ranks', 'rows', 'candidates', 'visible')
    for length in (8192, 131072, 262144, 524288, 1048576):
        for batch in (1, 2, 4, 8):
            for ratio in (1, 2):
                total = 0
                for rank in range(8):
                    rows, pos, _ = examples(length, batch, ratio, rank)
                    for row, p in zip(rows, pos):
                        total += sum(v >= 0 and (v + 1) * ratio <= p + 1 for v in row)
                count = len(STEPS) * batch * 8
                yield (length, batch, ratio, 8, count, count * TOPK, total)


if __name__ == '__main__':
    import csv
    import sys

    for cache, num in ((BASE, 31755), (PAIR, 40274)):
        validate_addresses(cache, num)
    csv.writer(sys.stdout, lineterminator='\n').writerows(host_totals())
