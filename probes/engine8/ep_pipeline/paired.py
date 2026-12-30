"""Paired 910C graph replay. Predict the slow-pair workload, then measure a real return."""
import argparse
import ctypes as c
from datetime import timedelta
import json
from pathlib import Path
import sys
from statistics import median

import numpy as np
import torch
import torch.distributed as dist
import torch_npu  # noqa: F401

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'comm8_fanout'))
from ipc import Window  # noqa: E402


def load(path):
    fn = c.CDLL(str(path.resolve(strict=True))).exchange
    fn.argtypes = [c.c_void_p]*7+[c.c_int]
    fn.restype = None
    return fn


def validate(plan):
    from replay_layout import validate as check_masks
    if plan.dtype != np.int32 or plan.ndim != 5 or plan.shape[:2] != (2, 4) or plan.shape[3:] != (40, 56):
        raise ValueError("Use a pair_layout.py output")
    for side in plan:
        check_masks({k: v[..., :48] for k, v in zip(("0", "2", "3", "8"), side, strict=True)})
        lengths = (side[..., :36] < 48).sum(-1)
        if (not np.array_equal(lengths[2]-lengths[1], side[2, ..., 48])
                or not np.array_equal(side[2, ..., 49], np.minimum(lengths[1], lengths[2]))
                or np.any(np.abs(side[2, ..., 48]) > 4) or side[[0, 1, 3], ..., 48:].any()
                or not np.array_equal(side[2, ..., :48], side[3, ..., :48])):
            raise ValueError("Invalid row counts or dry run")
    if np.any(plan[0, 2, ..., 48] != -plan[1, 2, ..., 48]):
        raise ValueError("Asymmetric transfer")


def check_epoch(window, expected):
    state = torch.empty((40, 32, 32), dtype=torch.int32, device='cpu')
    window.acl("aclrtMemcpy", c.c_void_p(state.data_ptr()), c.c_size_t(state.nbytes),
               c.c_void_p(window.local.value+40*262144), c.c_size_t(state.nbytes), 2)
    if not ((state[:, :4, 0] == expected).all() and not state[:, :, 1:].any() and not state[:, 4:].any()):
        raise RuntimeError("Peer timeout, missing layer or overwritten slot")


def run(args, window, rng, stream, node, params, issue, outputs):
    rank = window.rank
    timers = [load(args.exchange/name) for name in ("scatter.so", "scatter_ticks.so")]
    plan = np.load(args.plan, allow_pickle=False)
    validate(plan)
    tables = torch.from_numpy(plan[rank].copy()).npu()
    labels = tables[0, 0].clone()
    ticks = torch.zeros((40, 4, 16), dtype=torch.int64, device="npu")
    nodes = [node() for _ in range(40)]
    banks = [[outputs() for _ in range(40)] for _ in timers]
    for _ in range(3):
        issue(0, nodes[0], params(labels[0], banks[0][0]), True)
    stream.synchronize()
    graphs, shared = [], []
    grid_test = args.headroom is not None
    configs = [(0, 0), (1, 1)]
    if grid_test:
        configs += [(0, 1)]
    for ix, buffer in configs:
        fn, bufs = timers[ix], banks[buffer]
        graph = torch.npu.NPUGraph()
        z = []
        dist.barrier()
        with torch.npu.graph(graph, stream=stream):
            for j, op in enumerate(nodes):
                z.append(issue(int(grid_test and buffer), op, params(labels[j], bufs[j], j), True))
                fn(stream.npu_stream, bufs[j][4].data_ptr(), bufs[j][2].data_ptr(), labels[j, 48:].data_ptr(),
                   window.local, window.remote, ticks[j].data_ptr(), j)
        graphs.append(graph)
        shared.append(z)
    stream.synchronize()
    check_epoch(window, 0)
    generation = 0
    report = dict(seed=args.seed, grid_test=grid_test, times=[[] for _ in range(4)], waits=[], checked=0, moved=0)
    for step in range(tables.shape[1]):
        # Original assignment on the same pair vs reassigned with return.
        checks = [(0, 1), (1, 2), (0, 2)]
        if grid_test:
            checks += [(2, 2), (0, 0), (2, 0)]
        for i, mode in checks:
            labels.copy_(tables[mode, step])
            for buf in banks[int(i != 0)]:
                buf[4].fill_(i-3)
                buf[2].fill_(i-3)
            stream.synchronize()
            dist.barrier()
            graphs[i].replay()
            stream.synchronize()
            generation += 1
            check_epoch(window, generation)
            if mode == 1 or (mode == 0 and i == 0):
                continue
            valid = (plan[rank, min(mode, 1), step, :, :36] < 48).sum(-1)
            for j, count in enumerate(valid):
                for field, size in ((2, count), (4, 2*count)):
                    a, b = (bufs[j][field][:size].cpu().view(torch.uint8) for bufs in banks)
                    assert torch.equal(a, b), (rank, step, j, field, count)
                assert torch.equal(shared[0][j].cpu(), shared[max(i, 1)][j].cpu())
            if mode == 2:
                returned = valid
        report["checked"] += int(returned.sum())
        samples = ticks.cpu().numpy()
        assert samples[..., 0].min() > 0 and np.all(np.diff(samples[..., :7]) >= 0) and not samples[..., 7:].any()
        for j, rows in enumerate(samples[..., :7]):
            count = int(plan[rank, 2, step, j, 48])
            report["moved"] += max(count, 0)
            report["waits"].append([count, int(returned[j]), (rows-rows[:, 0].min()).tolist()])
        events = [[] for _ in range(4)]
        stream.synchronize()
        dist.barrier()
        for it in range(args.pairs+1):
            order = list(range(4))
            rng.shuffle(order)
            for m in order+order[::-1]:
                labels.copy_(tables[(0, 0, 2, 2)[m] if grid_test else m, step])
                a, b = (torch.npu.Event(enable_timing=True) for _ in range(2))
                a.record()
                graphs[2 if grid_test and m % 2 else 0].replay()
                b.record()
                generation += 1
                if it:
                    events[m].append((a, b))
        stream.synchronize()
        check_epoch(window, generation)
        values = torch.tensor([[a.elapsed_time(b) for a, b in pair] for pair in events], dtype=torch.float64)
        dist.all_reduce(values, op=dist.ReduceOp.MAX)
        for i, row in enumerate(values.tolist()):
            report["times"][i].append(median(row))
    stream.synchronize()
    report["generation"] = generation
    print("verified", rank, report["checked"], report["moved"], generation, flush=True)
    with (args.out/f'rank{rank}.json').open('x') as f:
        json.dump(report, f, allow_nan=False)


def worker(rank, args):
    from overlap import main
    if not __debug__ or torch.npu.device_count() != 2:
        raise RuntimeError("Expose just two SIO-linked devices with assertions enabled")
    torch.set_num_threads(1)
    torch.npu.set_device(rank)
    dist.init_process_group('gloo', init_method='file://'+str(args.out/'gloo'), world_size=2,
                            rank=rank, timeout=timedelta(seconds=150))
    window = Window(None)
    window.open()
    main(args, window)
    window.release()
    dist.destroy_process_group()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('lib', 'exchange', 'share', 'd84', 'plan', 'out'):
        p.add_argument('--'+key, type=Path, required=True)
    p.add_argument('--headroom', type=Path, help='pair 18C and 24C with and without reassignments')
    p.add_argument('--seed', type=int, default=710)
    p.add_argument('--pairs', type=int, default=3, choices=range(1, 15))
    args = p.parse_args()
    args.out = args.out.resolve()
    args.out.mkdir()
    args.rank, args.layers = 0, 40
    torch.multiprocessing.spawn(worker, args=(args,), nprocs=2, join=True)
