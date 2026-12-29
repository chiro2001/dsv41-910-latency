"""Bitwise check of reordered T5 projection across eager and graph replay."""
import argparse
import itertools
import json


def cases():
    yield from itertools.permutations(range(5))
    yield (4, 1, 4, 0, 4)
    yield (0,) * 5
    yield (4,) * 5


def data(torch, g):
    # Products are exactly representable in FP32. Include cancellation where
    # reassociating the last two additions would change the final BF16.
    x = torch.randn(5, 4, 5120, generator=g).bfloat16()
    p = torch.randint(-250, 251, (5, 4), generator=g).float() / 256
    p[0] = 1
    x[0, :, 0] = torch.tensor([2**26, 1, -(2**26), 1]).bfloat16()
    v = x.float() * p.unsqueeze(-1)
    ref = (((v[:, 0] + v[:, 1]) + v[:, 2]) + v[:, 3]).bfloat16()
    if ref[0, 0].item() != 1:
        raise ValueError('invalid reduction oracle')
    return x, p, ref


def run(torch, stream, dtype):
    from ordered import ordered_project

    g = torch.Generator().manual_seed(5441)
    h, weights, reference = data(torch, g)
    x, p = h.to('npu'), weights.to('npu')
    y = x.new_empty((5, 5120))
    index = torch.tensor([4, 0, 1, 3, 2], dtype=dtype, device='npu')

    def launch():
        ordered_project[(25,)](x, p, y, index)

    def compare(rows):
        want = reference[list(rows)].view(torch.int16)
        got = y.cpu().view(torch.int16)
        if not torch.equal(want, got):
            raise ValueError((rows, int((want != got).sum())))

    launch()
    compare([4, 0, 1, 3, 2])
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream):
        launch()
    count = 0
    for rows in cases():
        h, weights, reference = data(torch, g)
        x.copy_(h)
        p.copy_(weights)
        index.copy_(torch.tensor(rows, dtype=dtype))
        graph.replay()
        compare(rows)
        count += 1
    print(json.dumps(dict(dtype=str(dtype), replays=count, values=count*y.numel(), mismatches=0)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', type=int, default=0, help='logical NPU index')
    args = parser.parse_args()
    import torch
    import torch_npu  # noqa: F401
    torch.set_num_threads(1)
    torch.npu.set_device(args.device)
    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        for dtype in (torch.int32, torch.int64):
            run(torch, stream, dtype)


if __name__ == '__main__':
    main()
