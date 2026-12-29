"""Correctness-only T5 down projections, one visible 910B/910C device."""
import argparse
import ctypes
import json
import os
from pathlib import Path

import numpy as np

from reference import (COUNTS, E, K, N, ROWS, SENTINEL, nz_matrix, packed_matrix,
                       route, routed_ref, same, self_test)


def capture(torch, stream, name, tensors, grid=None):
    """Capture one launch per layer with fixed pointers and dynamic buffer contents."""
    library = ctypes.CDLL(str(Path(__file__).resolve().with_name(name + '.so')))
    launch = getattr(library, 't5_' + name + '_launch')
    launch.argtypes = [ctypes.c_void_p] * (1 + len(tensors))
    if grid is not None:
        launch.argtypes += [ctypes.c_uint32]
    launch.restype = None
    calls = []
    for items in zip(*tensors):
        if any(not t.is_contiguous() or t.data_ptr() % 32 for t in items):
            raise ValueError('Need contiguous, 32-byte aligned inputs')
        calls.append([stream.npu_stream, *(t.data_ptr() for t in items)])
    if grid is not None:
        for call in calls:
            call.append(grid)

    def invoke():
        for call in calls:
            launch(*call)

    invoke()
    stream.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream):
        invoke()
    return graph


def routed(torch, stream, layers, grid):
    from pack import pack_w2

    rng = np.random.default_rng(412)
    nz, packed = [], []
    for layer in range(layers):
        raw = rng.integers(-128, 128, (E, 80, K, 32), dtype=np.int8)
        weights = pack_w2(torch.from_numpy(raw).to('npu'))
        # Check every signed coefficient independently before any matrix products.
        actual = weights.cpu().numpy()
        for e in range(E):
            same(packed_matrix(actual[e]), nz_matrix(raw[e]), ('pack', layer, e))
        nz.append(raw)
        packed.append(weights)
        del actual
    # Vary representable scales across layers, experts and columns. The reference
    # includes FP16 rounding, without introducing ambiguities from scale truncation.
    exponent = rng.integers(-12, -8, (layers, E, N))
    scales = np.exp2(exponent).astype(np.float32)
    sc = torch.from_numpy(scales.view(np.int32).astype(np.int64)).to('npu')
    x = torch.zeros((layers, ROWS, K), dtype=torch.int8, device='npu')
    tags = torch.full((layers, 16), -1, dtype=torch.int32, device='npu')
    y = torch.empty((layers, 32, N), dtype=torch.float16, device='npu')
    graph = capture(torch, stream, 'routed', (x, tags, packed, sc, y), grid)
    checked = 0
    for case, count in enumerate(COUNTS):
        meta = [route(case, i) for i in range(layers)]
        values = rng.integers(-128, 128, (layers, ROWS, K), dtype=np.int8)
        if case == 2:
            values[:, 0, :K//2] = -120  # 0x88, two -8 nibbles
            values[:, 0, K//2:] = 119   # 0x77, two +7 nibbles
        x.copy_(torch.from_numpy(values))
        tags.copy_(torch.from_numpy(np.stack([t for _, t in meta])))
        y.fill_(SENTINEL)
        graph.replay()
        out = y.cpu().view(torch.int16).numpy()
        for i, (groups, _) in enumerate(meta):
            ref = routed_ref(values[i], nz[i], scales[i], groups)
            same(out[i], ref, ('FP16/guards', case, i))
        checked += count * layers * 2 * N
    print(json.dumps(dict(probe='routed', grid=grid, layers=layers, replays=len(COUNTS),
                          packed_int4=layers*E*K*N, fp16=checked,
                          untouched_fp16=layers*len(COUNTS)*32*N-checked, mismatches=0)), flush=True)


def shared(torch, stream, layers):
    rng = np.random.default_rng(413)
    x = torch.zeros((layers, 5, 288), dtype=torch.int8, device='npu')
    w = torch.zeros((layers, 20, 9, 256, 32), dtype=torch.int8, device='npu')
    ws = torch.ones((layers, N), dtype=torch.bfloat16, device='npu')
    # Eight FP32 elements per layer keep each vector aligned. Only five are used.
    xs = torch.ones((layers, 8), dtype=torch.float32, device='npu')
    raw = torch.empty((layers, 6, N), dtype=torch.int32, device='npu')
    y = torch.empty((layers, 6, N), dtype=torch.bfloat16, device='npu')
    graph = capture(torch, stream, 'shared', (x, w, ws, xs, raw, y))
    cases = 6
    for case in range(cases):
        x0 = torch.from_numpy(rng.integers(-128, 128, tuple(x.shape), dtype=np.int8))
        w0 = torch.from_numpy(rng.integers(-128, 128, tuple(w.shape), dtype=np.int8))
        if case < 3:
            x0.fill_((0, -128, 127)[case])
        if case == 3:
            w0.fill_(-128)
        ws0 = torch.from_numpy(rng.uniform(.0001, .004, tuple(ws.shape))).bfloat16()
        xs0 = torch.from_numpy(rng.uniform(.0001, .04, tuple(xs.shape))).float()
        for dst, src in zip((x, w, ws, xs), (x0, w0, ws0, xs0)):
            dst.copy_(src)
        raw.fill_(-123456789)
        y.fill_(-512)
        graph.replay()
        ints = raw.cpu().numpy()
        bits = y.cpu().view(torch.int16).numpy()
        ref = torch.full(tuple(raw.shape), -123456789, dtype=torch.int32)
        bf = torch.full(tuple(y.shape), -512, dtype=torch.bfloat16)
        for i in range(layers):
            matrix = w0[i].permute(0, 2, 1, 3).reshape(N, 288).int()
            product = x0[i].int() @ matrix.T
            ref[i, :5] = product
            bf[i, :5] = (product.float() * (ws0[i].float() * xs0[i, :5, None])).bfloat16()
        same(ints, ref.numpy(), ('shared INT32/guards', case))
        same(bits, bf.view(torch.int16).numpy(), ('shared BF16/guards', case))
    print(json.dumps(dict(probe='shared', grid=2, layers=layers, replays=cases,
                          int32=cases*layers*5*N, bf16=cases*layers*5*N,
                          untouched_per_dtype=cases*layers*N, mismatches=0)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cpu-only', action='store_true', help='Check reference layouts and routes without CANN')
    parser.add_argument('--cores', type=int, choices=(20, 24), default=20)
    parser.add_argument('--layers', type=int, choices=range(3, 9), default=3)
    parser.add_argument('--only', choices=('routed', 'shared', 'both'), default='both')
    args = parser.parse_args()
    if args.cpu_only or args.only != 'shared':
        self_test(args.layers)
        print(json.dumps(dict(probe='cpu_layout', byte_pairs=65536, route_cases=len(COUNTS),
                              layers=args.layers, mismatches=0)), flush=True)
    if args.cpu_only:
        return
    if os.getenv('TASK_QUEUE_ENABLE') != '0':
        parser.error('Set TASK_QUEUE_ENABLE=0 for current-stream launches')
    import torch
    import torch_npu  # noqa: F401

    torch.set_num_threads(1)
    if torch.npu.device_count() != 1:
        parser.error('Expose exactly one allocated device')
    torch.npu.set_device(0)
    torch.npu.set_device_limit(0, args.cores, 2 * args.cores)
    if torch.npu.get_device_limit(0)['cube_core_num'] != args.cores:
        raise RuntimeError('Unexpected Cube limit')
    print(json.dumps(dict(device=torch.npu.get_device_name(0), core_limit=args.cores)), flush=True)
    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.inference_mode(), torch.npu.stream(stream):
        if args.only != 'shared':
            routed(torch, stream, args.layers, 22 if args.cores == 24 else 20)
        if args.only != 'routed':
            shared(torch, stream, args.layers)
        stream.synchronize()


if __name__ == '__main__':
    main()
