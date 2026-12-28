"""Exercise all TP8 Engram partitions on one device, with no model or HCCL."""

import torch
import torch_npu  # noqa: F401
from prepare_lookup910 import _look, _publish_pair


def require_same(x, y, what):
    if x.shape != y.shape or x.dtype != y.dtype or not torch.equal(x.cpu(), y.cpu()):
        raise ValueError("Mismatch in " + what)


def check_layout():
    source = torch.arange(8 * 2 * 6 * 3 * 256, dtype=torch.int32).reshape(8, 2, 6, 3, 256)
    source = (source * 37 % 65521 - 32760).to(torch.int16).view(torch.bfloat16)
    outputs = [torch.empty((6, 6144), dtype=torch.bfloat16, device="npu") for _ in range(2)]
    _publish_pair[(24,)](source.npu(), *outputs)
    for i, output in enumerate(outputs):
        expected = source[:, i].permute(1, 0, 2, 3).reshape(6, 6144)
        require_same(output.view(torch.int16), expected.view(torch.int16), "rank order")


def cases():
    return (
        (0, [2, 3, 4, 5, 6, 7], [-1, -1, -1]),
        (3, [11, 163, 162, 5, 12, 7], [19, 5, 0]),
        (127, [11, 77, 3, 199, 162, 13], [163, -1, 18]),
        (2047, [16, 5, 17, 9, 161, 10], [8, 13, 4]),
        (8150, [9, 21, 15, 19, 32, 8], [1, 5, 2]),
    )


@torch.inference_mode()
def test():
    torch.npu.set_device(0)
    check_layout()
    gen = torch.Generator().manual_seed(277)
    voc, img, pad, chunk = 193, 162, 0, 32
    mapping = torch.randperm(voc, generator=gen, dtype=torch.int32)
    mapping[5] = -1
    factors = torch.randint(1, 1 << 44, (2, 4), dtype=torch.int64, generator=gen)
    primes = torch.tensor([[11, 13, 17] * 8, [29, 31, 37] * 8], dtype=torch.int64)
    offsets = primes.cumsum(1) - primes
    params = tuple(x.npu() for x in (mapping, factors, primes, offsets))

    def bank(rows):
        # Use unequal chunk counts to catch reads of the other layer's tail.
        k = (rows + chunk - 1) // chunk
        codes = torch.randint(-127, 128, (k * chunk, 256), dtype=torch.int8, generator=gen)
        scales = torch.rand((k * chunk, 8), generator=gen)

        def ptrs(x):
            return torch.tensor([y.data_ptr() for y in x.split(chunk)], device="npu", dtype=torch.int64)

        a, b = codes.npu(), scales.npu()
        target = (codes.float() * scales.repeat_interleave(32, 1)).bfloat16()
        return (a, b), ptrs(a), ptrs(b), target

    def dead(x):
        return img <= x <= img + 1

    for rank in range(8):
        head = 3 * rank
        starts = offsets[:, head].tolist()
        ends = (offsets[:, head + 2] + primes[:, head + 2]).tolist()
        skip = [1, 13]
        banks = [bank(e - s + o) for s, e, o in zip(starts, ends, skip)]
        for base, ids, hist in cases():
            mask = torch.zeros(6, dtype=torch.bool, device="npu")
            hashes = torch.full((2, 6, 3), -1, dtype=torch.int32, device="npu")
            rows = torch.empty((2, 6, 3, 256), dtype=torch.bfloat16, device="npu")
            _look[(36,)](
                torch.tensor(ids, dtype=torch.int32, device="npu"),
                torch.arange(base, base + 6, device="npu"),
                torch.tensor(hist, dtype=torch.int32, device="npu"),
                *params,
                mask,
                hashes,
                rows,
                banks[0][1],
                banks[1][1],
                banks[0][2],
                banks[1][2],
                pad,
                voc,
                img,
                img + 1,
                head,
                starts[0],
                ends[0],
                skip[0],
                starts[1],
                ends[1],
                skip[1],
                chunk,
                True,
                False,
                32,
                num_warps=4,
            )
            idx = torch.empty((2, 6, 3), dtype=torch.int32)
            expected = torch.empty((2, 6, 3, 256), dtype=torch.bfloat16)
            for layer in range(2):
                for t in range(6):
                    for h in range(head, head + 3):
                        val = 0
                        blocked = False
                        for shift in range(h // 8 + 2):
                            tok = ids[t - shift] if t >= shift else hist[shift - t - 1]
                            x = int(mapping[tok]) if 0 <= tok < voc else pad
                            blocked |= base + t < shift or dead(tok) or x == -1
                            val ^= (pad if blocked else x) * int(factors[layer, shift])
                        j = val % int(primes[layer, h]) + int(offsets[layer, h])
                        idx[layer, t, h - head] = j
                        expected[layer, t, h - head] = banks[layer][3][j - starts[layer] + skip[layer]]
            require_same(hashes, idx, "hash")
            require_same(mask, torch.tensor([not dead(i) for i in ids]), "mask")
            require_same(rows.view(torch.int16), expected.view(torch.int16), "dequantized rows")
    print("T6_LOOKUP_OK ranks=8 cases=40 layout=73728 hashes=1440 values=368640")


if __name__ == "__main__":
    test()
