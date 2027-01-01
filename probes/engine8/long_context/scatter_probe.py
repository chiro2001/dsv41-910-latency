"""Exercise the original paged write kernels on private synthetic cache planes.

Pass decoded graph inputs directly to kv910.store. This diagnostic does not
change engine admission guards. No model, driver or device is needed for plan().
"""
from dataclasses import dataclass
BLOCK = 128


@dataclass(frozen=True)
class Plane:
    blocks: int
    stride: int
    page: int
    width: int
    offset: int
    flat: bool

    @property
    def row_bytes(self):
        return self.width * (1 if self.width == 128 else 2)

    def span(self, p, q):
        if not (0 <= p < self.blocks and 0 <= q < self.page):
            raise ValueError('slot outside cache')
        pos = self.offset + q * self.row_bytes
        if not 0 <= pos < pos + self.row_bytes <= self.stride:
            raise ValueError('row crosses page boundary')
        return p * self.stride + pos, self.row_bytes

    def coords(self, rows, variant):
        if rows < 3 or rows > 48 or variant not in (0, 1, 2):
            raise ValueError('invalid row count or replay')
        # Test high pages before and after both 2-GiB and 4-GiB boundaries.
        pages = [self.blocks - 1, 0]
        for limit in (2**31, 2**32):
            edge = (limit + self.stride - 1) // self.stride
            pages.extend(p for p in (edge - 1, edge) if p < self.blocks)
        pages.extend(range(100, 100 + rows))
        points = [(p, self.page - 1 if (i + variant) % 2 == 0 else 0)
                  for i, p in enumerate(pages[:rows])]
        if variant == 1:
            points[1::3] = [(-1, -1)] * len(points[1::3])
        if variant == 2:
            points = [(-1, -1)] * rows
        return points


def plan():
    for blocks, stride, page in ((36617, 131072, 64), (36617, 147712, 128),
                                 (46445, 131072, 64), (46445, 147712, 128),
                                 (46445, 73856, 64)):
        for width in (512, 128):
            plane = Plane(blocks, stride, page, width, 0 if width == 512 else page * 1024, False)
            yield plane, (3, 6, 12, 24, 48) if page == 64 else (6, 12, 24, 48)
        if stride >= BLOCK * 1024:
            yield Plane(blocks, stride, BLOCK, 512, 0, True), (5, 10, 20, 40)
            if page != BLOCK:
                yield Plane(blocks, stride, BLOCK, 512, 0, False), (6, 12, 24, 48)


def draft_plan():
    """Linear int32 context slots and paired int32 query slots in the draft graph."""
    for blocks in (36617, 46445):
        for stride in (131072, 147712):
            for flat in (False, True):
                sizes = (6, 12, 24, 48) if flat else (5, 10, 20, 40)
                yield Plane(blocks, stride, BLOCK, 512, 0, flat), sizes


def check(plane, shapes, device='npu', *, flat_int32=False):
    """Use one full-stride cache at a time. Check every written row and all red zones."""
    import torch
    import kv910
    stride, width = plane.stride, plane.width
    dtype = torch.int8 if width == 128 else torch.bfloat16
    elt = plane.row_bytes // width
    raw = torch.empty((plane.blocks, stride), dtype=torch.uint8, device=device)
    for part in raw.split(256):
        part.zero_()
    cache = raw.view(dtype).as_strided((plane.blocks, plane.page, 1, width),
                                      (stride // elt, width, width, 1), plane.offset // elt)
    def labels(coords):
        if plane.flat:
            return torch.tensor([p * plane.page + q if p >= 0 else -1 for p, q in coords], dtype=torch.int32 if flat_int32 else torch.int64)
        return torch.tensor(coords, dtype=torch.int32)
    written = 0
    for rows in shapes:
        # Noncontiguous updates, same strides during graph capture and replay.
        src = torch.zeros((rows, 2, width), dtype=dtype, device=device)
        val = src[:, 1]
        ids = labels(plane.coords(rows, 2)).to(device)
        def store():
            kv910.store(cache, ids, val)
        store()
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            store()
        for variant in range(3):
            cpu = ((torch.arange(rows * 2 * width).reshape(rows, 2, width) + 7 * variant) % 113 + 1).to(dtype)
            coords = plane.coords(rows, variant)
            src.copy_(cpu)
            ids.copy_(labels(coords))
            graph.replay()
            torch.npu.synchronize()
            for i, (p, q) in enumerate(coords):
                if p < 0:
                    continue
                off, size = plane.span(p, q)
                # Inspect backing bytes independently of the typed cache view.
                expected = cpu[i, 1].view(torch.uint8)
                target = raw[p, off % stride:off % stride + size]
                if not torch.equal(target.cpu(), expected):
                    raise RuntimeError((plane, rows, variant, i, 'write mismatch'))
                target.zero_()
                written += 1
        del graph
    # A wrong-page write or an extra write on negative slots must not survive.
    checks = [part.view(torch.int32).ne(0).any() for part in raw.split(256)]
    if torch.stack(checks).cpu().any().item():
        raise RuntimeError((plane, 'bytes changed outside the expected rows'))
    return written


if __name__ == '__main__':
    import torch
    import torch_npu  # noqa: F401
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--draft', action='store_true')
    args = parser.parse_args()
    for i, (plane, sizes) in enumerate(draft_plan() if args.draft else plan()):
        print(i, plane, check(plane, sizes, flat_int32=args.draft), flush=True)
        torch.npu.empty_cache()
