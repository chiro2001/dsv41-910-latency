"""Online SIO migration budget with W4A8 routed and W8 shared experts."""
import argparse
import ctypes as c
from pathlib import Path
import json
from statistics import median

import numpy as np
import torch
import torch.distributed as dist
import torch_npu  # noqa: F401

from check import load, outputs
from paired import worker, check_epoch, load as exchange
from online_check import library
from online_data import paired_inputs, read


def verify(before, after, rows):
    # Canonicalize into the original 36 slots using the exact lookup merge uses.
    vals = []
    for group in (before, after):
        tags, _, scale, idx, raw = [torch.stack(x) for x in zip(*group, strict=True)]
        i, t = idx.cpu().numpy(), tags.cpu().numpy()
        assert ((i == -1) | ((i >= 0) & (i < 36))).all()
        layers = np.arange(40)[:, None]
        label = t[layers, i]
        expert = (label >> 8) & 63
        live = (i >= 0) & (expert < 48)
        assert np.array_equal(live, rows[:, :36] < 48)
        assert np.array_equal(expert[live], rows[:, :36][live])
        take = torch.from_numpy(np.where(live, i+36*layers, 0).reshape(-1)).long().npu()
        result = []
        for value in (scale.view(1440, 1), raw.view(1440, 10240)):
            gathered = value.index_select(0, take).cpu().view(torch.uint8).numpy()
            result.append(gathered[live.ravel()])
        vals.append([label[live] & 255, *result])
    for name, x, y in zip(('hits', 'scale', 'raw'), *vals, strict=True):
        if not np.array_equal(x, y):
            raise RuntimeError((name, x.shape, np.count_nonzero(x != y)))
    return int(live.sum())


def run(args, window, rng, stream, side, node, shared):
    rank = window.rank
    plan = paired_inputs(*read(args), rank)
    graph_input = torch.from_numpy(plan).npu()
    control = load(args.headroom, False)
    candidate = load(args.lib/'online_route.so', False)
    schedule = library(args.lib/'online.so')
    scatter = exchange(args.lib/'scatter.so')
    migrate = exchange(args.lib/'scatter_sparse.so') if args.skip_empty else scatter
    torch.npu.manual_seed(args.seed)

    def rand(*shape):
        return torch.randint(-127, 128, shape, dtype=torch.int8, device='npu')

    def scale(n):
        return torch.full((96, n), 2.0**-15, dtype=torch.float32, device='npu').view(torch.int32).long()

    # Each synthetic pair has 96 distinct expert matrices. Rotate 40 copies
    # of the local bank. Before each graph batch, update only the three replicas
    # to match the selected logical pair. No copying is allowed inside a step.
    template = (rand(96, 72, 5120, 32), scale(4608), rand(96, 80, 2304, 32),
                scale(5120), torch.randn((96, 4608), device='npu'))
    bank = [tuple(torch.cat([t[48*rank:48*(rank+1)], t[:3]]) for t in template) for _ in range(40)]
    x = rand(12, 2560)
    sx = torch.rand(6, device='npu')+.1
    raw = torch.empty((51, 12, 4608), device='npu', dtype=torch.float16)
    nodes = [node() for _ in range(40)]
    labels = graph_input[0, 0].clone()
    routes = graph_input[0, 2].clone()
    work = graph_input[0, 3].clone()
    banks = [[outputs() for _ in range(40)] for _ in range(2)]
    log = torch.zeros((40, 6, 16), device='npu', dtype=torch.int64)

    def issue(j, mode):
        w, sw, dw, ds, bias = bank[j]
        info, mid, ts, idx, dy = banks[int(mode >= 2)][j]
        side.wait_stream(stream)
        with torch.npu.stream(side):
            z = shared(nodes[j], True)
        if mode >= 2:
            schedule(stream.npu_stream, routes[j].data_ptr(), work[j].data_ptr(), log[j].data_ptr(), mode-2)
        meta = work[j] if mode >= 2 else labels[j]
        tensors = (x, meta, w, sw, raw, info, bias, sx, mid, ts, idx, dw, ds, dy)
        fn = candidate if mode >= 2 else control
        fn(stream.npu_stream, *(v.data_ptr() for v in tensors), 0, 1)
        stream.wait_stream(side)
        if mode:
            send = migrate if mode >= 2 else scatter
            send(stream.npu_stream, dy.data_ptr(), ts.data_ptr(), meta[48:].data_ptr(),
                    window.local, window.remote, log[j].data_ptr(), j)
        return z

    for _ in range(3):
        issue(0, 0)
    graphs, shared_results = [], []
    for mode in range(4):
        graph = torch.npu.NPUGraph()
        dist.barrier()
        with torch.npu.graph(graph, stream=stream):
            shared_results.append([issue(j, mode) for j in range(40)])
        graphs.append(graph)
    stream.synchronize()
    check_epoch(window, 0)
    generation = 0
    # An unfenced graph can finish milliseconds earlier on the lighter
    # lane. Align both streams immediately BEFORE every start event. Use
    # an independent mailbox outside the 40-layer exchange state.
    align_base = 12*1024*1024
    align_meta = torch.zeros(8, device='npu', dtype=torch.int32)
    align_count = 0
    report = dict(skip_empty=args.skip_empty, steps=len(plan), checks=0, moved=0, times=[[] for _ in range(5)])
    for k, frame in enumerate(plan):
        # Changing which logical pair is represented is a test harness operation.
        for j in range(40):
            packed = int(frame[2, j, 61-rank])
            for h in range(3):
                src = 48*(1-rank)+((packed>>(8*h))&255)
                for t, v in zip(template, bank[j], strict=True):
                    v[48+h].copy_(t[src])
        routes.copy_(graph_input[k, 2])
        labels.copy_(graph_input[k, 1])
        for mode in (0, 2, 3):
            for info, _, ts, idx, dy in banks[int(mode != 0)]:
                info.fill_(-1)
                idx.fill_(-1)
                ts.fill_(-3-mode)
                dy.fill_(-3-mode)
            work.fill_(-1)
            stream.synchronize()
            dist.barrier()
            graphs[mode].replay()
            stream.synchronize()
            if mode:
                generation += 1
                check_epoch(window, generation)
                assert np.array_equal(frame[3], work.cpu().numpy())
                assert torch.equal(torch.stack(shared_results[0]).cpu(), torch.stack(shared_results[mode]).cpu())
                hits = verify(*banks, frame[1])
        report['checks'] += hits
        report['moved'] += int(np.maximum(frame[3, :, 48], 0).sum())
        times = [[] for _ in range(5)]
        stream.synchronize()
        dist.barrier()
        for it in range(args.pairs+1):
            order = list(range(5))
            rng.shuffle(order)
            for m in order+order[::-1]:
                # A: unmodified, B: same with notification, C: new pair
                # original load, D/E: new pair after online migration.
                mode = [0, 1, 0, 2, 3][m]
                labels.copy_(graph_input[k, int(m >= 2)])
                a, b = (torch.npu.Event(enable_timing=True) for _ in range(2))
                scatter(stream.npu_stream, banks[0][0][4].data_ptr(), banks[0][0][2].data_ptr(),
                        align_meta.data_ptr(), window.local.value+align_base, window.remote.value+align_base,
                        log[0].data_ptr(), 0)
                align_count += 1
                a.record()
                graphs[mode].replay()
                b.record()
                generation += int(mode != 0)
                if it:
                    times[m].append((a, b))
        stream.synchronize()
        check_epoch(window, generation)
        state = torch.empty((32, 32), dtype=torch.int32, device='cpu')
        window.acl("aclrtMemcpy", c.c_void_p(state.data_ptr()), c.c_size_t(state.nbytes),
                   c.c_void_p(window.local.value+align_base+40*262144), c.c_size_t(state.nbytes), 2)
        if not ((state[:4, 0] == align_count).all() and not state[:, 1:].any() and not state[4:].any()):
            raise RuntimeError("Start alignment timeout or generation mismatch")
        values = torch.tensor([[a.elapsed_time(b) for a, b in row] for row in times], dtype=torch.float64)
        dist.all_reduce(values, op=dist.ReduceOp.MAX)
        for j, row in enumerate(values.tolist()):
            report['times'][j].append(median(row))
        if not rank:
            print('step', k, [round(v[-1], 4) for v in report['times']], flush=True)
    report['generation'] = generation
    report['aligned'] = align_count
    with (args.out/f'rank{rank}.json').open('x') as f:
        json.dump(report, f, allow_nan=False)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('lib', 'headroom', 'share', 'd84', 'workload', 'out'):
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--calibration', nargs='+', type=Path, required=True)
    p.add_argument('--skip-empty', action='store_true')
    p.add_argument('--seed', type=int, default=710)
    p.add_argument('--pairs', type=int, default=3, choices=range(1, 15))
    args = p.parse_args()
    args.out = args.out.resolve()
    args.out.mkdir()
    args.rank, args.layers, args.online = 0, 40, True
    torch.multiprocessing.spawn(worker, args=(args,), nprocs=2, join=True)
