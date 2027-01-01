"""Enumerate page placements without changing tensor values or the logical page size."""
from dataclasses import dataclass
import csv
import sys

from memory import GIB
from pool import BLOCK, POOL_BLOCK_BYTES, blocks

SOURCES = {2: 2, 8: 2, 14: 2, 20: 1}
LONG_BYTES = BLOCK * (1024 + 128 + 2)
SWA_BYTES = BLOCK * 1024
RING_BYTES = 32 * 1024 * 4


@dataclass(frozen=True)
class Layout:
    width: int
    order: tuple
    ring_width: int

    def __post_init__(self):
        if (sorted(self.order) != list(SOURCES) or self.width not in range(1, 5)
                or self.ring_width not in range(1, 4)):
            raise ValueError('invalid slot assignment')

    @property
    def strides(self):
        return tuple(max(LONG_BYTES // SOURCES[layer],
                         SWA_BYTES if i < self.width else 0,
                         RING_BYTES if i < self.ring_width else 0)
                     for i, layer in enumerate(self.order))

    @property
    def pages(self):
        return sum(self.strides)

    @property
    def window_groups(self):
        return (40 + self.width - 1) // self.width + (3 + self.width - 1) // self.width

    @property
    def ring_groups(self):
        return (3 + self.ring_width - 1) // self.ring_width

    def demand(self, limit, chunk):
        if limit < 1 or chunk < 1:
            raise ValueError('non-positive limit or chunk')
        inflight = min(limit, BLOCK - 1 + 2 * chunk)
        window = (inflight + BLOCK - 1) // BLOCK + 1
        return ((limit + BLOCK - 1) // BLOCK + self.ring_groups
                + self.window_groups * window)

    def views(self):
        """Return (allocation group, tensor, slot, byte offset in page, size)."""
        for i, layer in enumerate(self.order):
            rows = BLOCK // SOURCES[layer]
            yield 'long', f'kv{layer}', i, 0, rows * 1024
            yield 'long', f'index{layer}', i, rows * 1024, rows * 130
        for label, count, width, size in (
                ('state', 3, self.ring_width, RING_BYTES),
                ('target', 40, self.width, SWA_BYTES),
                ('draft', 3, self.width, SWA_BYTES)):
            for j in range(count):
                yield f'{label}{j // width}', f'{label}{j}', j % width, 0, size

    def check(self):
        # Different block IDs may alias the same slot at different page offsets.
        # One block ID cannot be live in two allocation groups at the same time.
        occupied = {}
        seen = set()
        for group, name, slot, pos, size in self.views():
            spans = occupied.setdefault((group, slot), [])
            if (name in seen or pos < 0 or pos + size > self.strides[slot]
                    or any(pos < end and pos + size > start for start, end in spans)):
                raise ValueError(f'unsafe placement for {name}')
            spans.append((pos, pos + size))
            seen.add(name)
        if len(seen) != 54:
            raise ValueError('missing layer views')


BASE = Layout(4, (2, 8, 14, 20), 3)
PAIR = Layout(2, (2, 20, 8, 14), 1)
OPTIONS = (BASE, Layout(3, (2, 20, 8, 14), 1), PAIR, Layout(1, (20, 2, 8, 14), 1))


def table():
    yield ('input', 'sessions', 'chunk', 'width', 'ring_width', 'groups',
           'bytes_per_block', 'blocks_per_session', 'pool_gib')
    for placement in OPTIONS:
        placement.check()
        for length in (131072, 524288):
            for chunk in (2048, 1024, 512):
                limit = length + 1152
                demand = placement.demand(limit, chunk)
                if placement == BASE and (demand != blocks(limit, chunk)
                                          or placement.pages != POOL_BLOCK_BYTES):
                    raise ValueError('baseline does not match block planner')
                yield (length, 8, chunk, placement.width, placement.ring_width,
                       1 + placement.window_groups + placement.ring_groups,
                       placement.pages, demand, f'{8 * demand * placement.pages / GIB:.5f}')


if __name__ == '__main__':
    csv.writer(sys.stdout, lineterminator='\n').writerows(table())
