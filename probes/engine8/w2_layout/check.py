"""Compare NZ and K-major W2 projections at T6 on one 910B/910C device."""
import argparse
import ctypes
import math
from pathlib import Path
from random import Random
from statistics import mean, median

import torch

from pack import pack_w2


def check_bytes(nz, packed):
    # Check the inverse using integer nibble operations independent of pack_w2.
    pairs = packed.cpu().transpose(1, 2).contiguous().view(5120, 1152).T.int()
    raw = torch.stack((pairs & 15, (pairs >> 4) & 15), dim=1).reshape(2304, 5120)
    expected = (raw[:, ::2] | raw[:, 1::2] << 4).to(torch.int8)
    actual = nz.cpu().transpose(0, 1).contiguous().view(2304, 2560)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def signed(values):
    return ((values.int() + 8) & 15) - 8


def products(x, nz, out):
    # Check non-adjacent K/N tiles for both signed MSD planes independently.
    # All output scales in this fixture are 2^-8.
    rows = x[0].cpu().reshape(2, 1152).int()
    act = torch.stack((signed(rows), signed(rows >> 4)), dim=-1).flatten(1)
    cols = [0, 1, 63, 64, 255, 256, 5119]
    w = torch.stack([signed(nz[j // 64, :, (j % 64) // 2] >> (4 * (j % 2))) for j in cols])
    expected = ((act @ w.T).float() / 256).half()
    torch.testing.assert_close(out[:2].cpu()[:, cols], expected, rtol=0, atol=0)


def route(rng, unique, offset):
    experts = sorted(rng.sample(range(48), unique))
    tags = []
    for i, who in enumerate(experts):
        hits = min(1 + (i + offset) % 6, 36 - len(tags) - (unique - i - 1))
        tags.extend([(who << 8) | hits] * hits)
    return tags + [-1] * (36 - len(tags)), len(tags), experts


def run(args):
    import torch_npu  # noqa: F401

    torch.npu.set_device(0)
    torch.npu.set_device_limit(0, args.cores, 2 * args.cores)
    if torch.npu.get_device_limit(0)["cube_core_num"] != args.cores:
        raise RuntimeError("Unexpected Cube limit")
    grid = 20 if args.cores == 20 else 22
    if args.prefetch:
        next_tile = ctypes.CDLL(str(Path(__file__).with_name("w2_prefetch.so").resolve())).w2_next_launch
        next_tile.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_uint32]
        next_tile.restype = None
    launch = ctypes.CDLL(str(Path(__file__).with_name("w2_layout.so").resolve())).w2_layout_launch
    launch.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_uint32] * 2
    launch.restype = None
    n = args.layers
    rng = Random(20261228)
    stream = torch.npu.Stream()
    torch.npu.set_stream(stream)
    gen = torch.Generator(device="npu").manual_seed(1049)
    nz, packed = [], []
    for _ in range(n):
        raw = torch.empty(48, 80, 2304, 32, dtype=torch.int8, device="npu")
        raw.random_(-128, 128, generator=gen)
        nz.append(raw)
        packed.append(pack_w2(raw))
        stream.synchronize()
    check_bytes(nz[0][47], packed[0][47])
    x = torch.empty((n, 36, 2304), dtype=torch.int8, device="npu")
    tags = torch.full((n, 40), -1, dtype=torch.int32, device="npu")
    scales = torch.full((n, 48, 5120), 1/256, device="npu").view(torch.int32).long()
    outs = [torch.empty((n, 72, 5120), dtype=torch.float16, device="npu") for _ in range(2)]
    graphs = [torch.npu.NPUGraph() for _ in range(2)]
    events = [[torch.npu.Event(enable_timing=True) for _ in range(2)] for _ in range(2)]
    sources = (packed, packed) if args.prefetch else (nz, packed)
    for m, weights in enumerate(sources):
        pointers = [tuple(t.data_ptr() for t in (x[i], tags[i], weights[i], scales[i], outs[m][i]))
                    for i in range(n)]
        with torch.npu.graph(graphs[m], stream=stream):
            for ptrs in pointers:
                if args.prefetch and m == 1:
                    next_tile(stream.npu_stream, *ptrs, grid)
                else:
                    launch(stream.npu_stream, *ptrs, 1 if args.prefetch else m, grid)
    times = [[], []]
    checked = 0
    for j in range(args.repeat + 6):
        unique = (0, 36, 1, 3, 6, 2)[j] if j < 6 else 1 + ((j - 6) % 6)
        live = [route(rng, unique, i+j) for i in range(n)]
        tags[:, :36].copy_(torch.tensor([z[0] for z in live], dtype=torch.int32))
        x.random_(-128, 128, generator=gen)
        for y in outs:
            y.fill_(-777)
        # Flip the launch order on each repetition of the six route sizes.
        for m in ((0, 1) if (j + j // 6) % 2 == 0 else (1, 0)):
            start, stop = events[m]
            start.record()
            graphs[m].replay()
            stop.record()
        stream.synchronize()
        if j >= 6:
            for m, (start, stop) in enumerate(events):
                times[m].append(start.elapsed_time(stop) * 1000 / n)
        if not torch.equal(outs[0].view(torch.int16), outs[1].view(torch.int16)):
            raise RuntimeError(("Projection mismatch", j))
        if j < 6 or j == args.repeat + 5:
            a = outs[0].cpu()
            for i, (_, size, experts) in enumerate(live):
                if (a[i, :2*size] == -777).any() or (a[i, 2*size:] != -777).any():
                    raise RuntimeError(("Invalid active extent", j, i, size))
                if size:
                    products(x[i], nz[i][experts[0]].cpu(), a[i])
        checked += 2 * sum(z[1] for z in live) * 5120
    print("grid", grid, "layers", n, "replays_per_path", j + 1, "live_values", checked)
    labels = ("packed", "prefetch") if args.prefetch else ("nz", "packed")
    for label, data in zip(labels, times):
        print(label, "us/layer", mean(data), "median", median(data), "p95", sorted(data)[math.ceil(.95*len(data))-1])
    print(labels[1] + "_wins", sum(b < a for a, b in zip(*times)), "pairs", args.repeat)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cores", type=int, choices=(20, 24), default=20)
    parser.add_argument("--layers", type=int, choices=range(1, 17), default=4)
    parser.add_argument("--repeat", type=int, default=48)
    parser.add_argument("--cpu-only", action="store_true")
    parser.add_argument("--prefetch", action="store_true",
                        help="Compare two packed W2 schedules using the same weight buffer")
    args = parser.parse_args()
    if args.repeat < 2:
        parser.error("--repeat must be >= 2")
    torch.set_num_threads(1)
    with torch.inference_mode():
        if args.cpu_only:
            # All adjacent byte pairs occur. Also cover a partial last block.
            data = torch.arange(1152 * 2560, dtype=torch.int32).view(1152, 2560)
            rows = torch.stack((data, data >> 8), dim=1).to(torch.int8)
            raw = rows.view(1, 2304, 80, 32).transpose(1, 2).repeat(5, 1, 1, 1).contiguous()
            for source, dest in zip(raw, pack_w2(raw)):
                check_bytes(source, dest)
            print("W2 layout round-trip passed")
        else:
            run(args)
