"""Pair different schedules on identical synthetic inputs over one physical SIO link."""
import argparse
import ctypes as ct
import datetime
import random
import statistics
import sys
import tempfile

import torch
import torch.distributed as dist

from check import B, H, I, ROOT, T, build_inputs, prepare, stack_inputs

sys.path.insert(0, str(ROOT.parent / 'comm8_fanout'))
from ipc import Window, SIZE

SLOT = 128 * 1024
ROUNDS = 8
WARM, BATCHES = 4, 32


def observe(window, width, epoch, slot):
    state = torch.empty(SLOT // 4, dtype=I)
    window.acl('aclrtMemcpy', ct.c_void_p(state.data_ptr()), ct.c_size_t(SLOT),
               ct.c_void_p(window.local.value + slot*SLOT), ct.c_size_t(SLOT), 2)
    for start in (16384, 18432):
        flags = state[start:start+64*32:32]
        assert flags.tolist() == [epoch]*width + [0]*(64-width), (slot, flags, epoch)
    return state[:T*H//2].view(B).view(T, H)


def paired(window, layout, modes, width, seed, base, stack=False, shared=False, serial=()):
    rank = window.rank
    tp = layout == 'tp'
    live = 36 if tp else (5, 8)[rank]
    args, _ = stack_inputs() if stack else build_inputs(layout, live)
    lib = ct.CDLL(str(ROOT / 'build' / f'lib{layout}_step.so'))
    launch = lib.run_stack if stack else (lib.run_group if tp else lib.run_ep_wave)
    launch.argtypes = [ct.c_void_p, ct.c_int, ct.c_int, ct.c_int, ct.POINTER(ct.c_void_p)]
    launch.restype = None
    if shared in ('joint', 'gate'):
        from joint import Joint
        branch = Joint(lib, 24 if width == 48 else 20, ROUNDS, modes, seed + rank, shared == 'gate')
    elif shared:
        from shared import Shared
        assert tp and stack
        branch = Shared(lib, 24 if width == 48 else 20, ROUNDS, modes, seed + rank, serial)
    # Rotate experts per node. Keep the source tensors alive for all graph replays.
    routes = []
    for j in range(ROUNDS):
        if tp:
            ids = (torch.arange(36, dtype=I)*11 + 43*j) % 384
            routes.append([ids.to('npu')])
        else:
            tags = torch.full((36,), -1, dtype=I)
            tags[:live] = (torch.arange(live, dtype=I) + (j*7) % (49-live)) * 256 + 1
            # Keep the sorted expert order required by W2 and spread owners across tokens.
            idx = torch.full((36,), -1, dtype=I)
            idx[torch.arange(live)*5 % 36] = torch.arange(live, dtype=I)
            routes.append([idx.to('npu'), tags.to('npu')])
    snapshots = []
    # Each graph writes distinct outputs. W2 scratch can be reused across launches.
    out = (0, 9, 10, 11, 12, 13, 15, 16, 18, 20)
    if stack:
        out += (23, 25, 29, 37)
    for _ in modes:
        snapshots.append([torch.empty_like(args[i]) for i in out])

    def issue(m):
        p = (ct.c_void_p * len(args))(*(v.data_ptr() for v in args))
        for i, t in zip(out, snapshots[m]):
            p[i] = t.data_ptr()
        stream = torch.npu.current_stream().npu_stream
        for j, ids in enumerate(routes):
            slot = base + m*ROUNDS + j
            assert (slot+1)*SLOT <= SIZE
            p[21], p[22] = window.local.value+slot*SLOT, window.remote.value+slot*SLOT
            for pos, v in enumerate(ids):
                p[26+pos] = v.data_ptr()
            if shared:
                branch.issue(m, j, p)
                continue
            if not stack:
                prepare(lib, stream, p, modes[m])
            launch(stream, 6, 1, modes[m]+100, p)

    def check(epoch):
        # Check all counters and the peer payload of the last node, whose other
        # outputs are also retained. The audit store is enabled for every mode.
        if shared:
            branch.check()
        result = [x.cpu() for x in snapshots[0]]
        sent = window.exchange(result[0].view(torch.uint8)).view(B)
        for m, bundle in enumerate(snapshots):
            for j in range(ROUNDS):
                recv = observe(window, 30 if modes[m] in (44, 54, 81, 91) else width, epoch, base + m*ROUNDS + j)
            assert torch.equal(sent, recv), (rank, modes[m], epoch)
            for pos, v in enumerate(bundle):
                assert torch.equal(v.cpu().view(torch.uint8), result[pos].view(torch.uint8)), (modes[m], epoch, pos)

    graphs = []
    torch.npu.synchronize()
    for m in range(len(modes)):
        dist.barrier()
        issue(m)
        torch.npu.synchronize()
    check(1)
    for m in range(len(modes)):
        graph = torch.npu.NPUGraph()
        dist.barrier()
        with torch.npu.graph(graph):
            issue(m)
        graphs.append(graph)
    a, b = (torch.npu.Event(enable_timing=True) for _ in range(2))
    rng = random.Random(seed)
    times = []
    for batch in range(WARM+BATCHES):
        order = list(range(len(modes)))
        rng.shuffle(order)
        if shared:
            branch.change()
        else:
            args[28 if tp else 29].normal_(std=0.02)
        torch.npu.synchronize()
        t = torch.zeros(len(modes), dtype=torch.float64)
        for m in order:
            dist.barrier()
            graphs[m].replay()
            a.record()
            graphs[m].replay()
            b.record()
            b.synchronize()
            t[m] = a.elapsed_time(b)*1000/ROUNDS
        t = torch.maximum(t, window.exchange(t))
        check(1+2*(batch+1))
        if batch >= WARM:
            times.append(t.tolist())
    if rank == 0:
        for m, code in enumerate(modes):
            values = [v[m] for v in times]
            baseline = m - m % 2 if serial else 0
            delta = [v[baseline]-v[m] for v in times]
            label = layout
            if serial:
                label += '-before-w1' if m in serial else '-after-w1'
            print(label, code, 'median_us', round(statistics.median(values), 3),
                  'saved_us', round(statistics.median(delta), 3), 'wins', sum(d > 0 for d in delta), flush=True)


def worker(rank, path, suite):
    torch.set_num_threads(1)
    torch.npu.set_device(rank)
    torch.manual_seed(1234+rank)
    dist.init_process_group('gloo', init_method='file://'+path, rank=rank, world_size=2,
                            timeout=datetime.timedelta(seconds=90))
    win = Window(None)
    win.open()
    if suite == 'tail':
        paired(win, 'tp', [92, 93, 94, 95, 96], 48, 1227, 0)
        paired(win, 'tp', [82, 83, 84, 85], 60, 1228, 48)
        paired(win, 'ep', [2, 3, 4, 5], 30, 1229, 96)
    elif suite == 'sync':
        paired(win, 'tp', [94, 97, 98, 99, 71, 72, 73, 91], 48, 1227, 0)
        paired(win, 'tp', [84, 87, 88, 89, 61, 62, 63, 81], 60, 1228, 64)
    elif suite == 'stack':
        paired(win, 'tp', [50, 51, 52, 53, 54, 55, 57], 48, 1227, 0, True)
        paired(win, 'tp', [40, 41, 42, 43, 44, 45, 47], 60, 1228, 64, True)
    elif suite == 'resume':
        paired(win, 'tp', [50, 31, 32, 33, 34, 58], 48, 1227, 0, True)
        paired(win, 'tp', [40, 21, 22, 23, 24, 48], 60, 1228, 48, True)
    elif suite == 'shared':
        paired(win, 'tp', [50, 55, 54, 58, 33, 34], 48, 1227, 0, stack=True, shared=True)
        paired(win, 'tp', [40, 45, 44, 48, 23, 24], 60, 1228, 48, stack=True, shared=True)
    elif suite in ('joint','gate'):
        paired(win, 'tp', [34, 50, 16 if suite == 'gate' else 15, 18 if suite == 'gate' else 17], 48, 1227, 0, stack=True, shared=suite)
        paired(win, 'tp', [24, 40, 12 if suite == 'gate' else 11, 14 if suite == 'gate' else 13], 60, 1228, 48, stack=True, shared=suite)
    elif suite == 'join':
        # Duplicate each mode. Only move the same parent-stream wait.
        paired(win, 'tp', [34, 34, 33, 33], 48, 1227, 0, stack=True, shared=True, serial=(0, 2))
        paired(win, 'tp', [24, 24, 23, 23], 60, 1228, 48, stack=True, shared=True, serial=(0, 2))
    torch.npu.synchronize()
    win.release()
    dist.destroy_process_group()


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Python checks required')
    parser = argparse.ArgumentParser()
    parser.add_argument('--suite', choices=('tail', 'sync', 'stack', 'resume', 'shared', 'join', 'joint', 'gate'), default='tail')
    opts = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        torch.multiprocessing.spawn(worker, args=(tmp+'/store', opts.suite), nprocs=2)
