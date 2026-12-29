"""A2 06H. Compare two pinned allocations in concurrent and one-at-a-time bursts."""
import argparse
from datetime import timedelta
import json
import math
import os
from pathlib import Path
import shutil
from statistics import median
import subprocess
import tempfile
from time import perf_counter_ns
import uuid

from weights import require

WORLD = 8
SIZE = 2 * 2**20
COPIES = 8
SAMPLES = 16
WARM = 3
CASES = ('graph2m', 'local2m', 'graph2m_b', 'graph2m_recapture', 'eager2m')
PHASES = ('parallel_1', 'solo', 'parallel_2')


def schedule():
    """All ranks enter the same barriers, including workers with no active copies."""
    for phase in PHASES:
        for owner in range(WORLD) if phase == 'solo' else (None,):
            for case in reversed(CASES) if phase == 'parallel_2' else CASES:
                yield phase, owner, case


def summarize(rows):
    require(len(rows) == WORLD, 'Incomplete ranks')
    for rank, row in enumerate(rows):
        require(row['rank'] == rank and row['soc'] == 'a2' and row['checked'] is True
                and set(row['windows']) == set(PHASES), 'Unexpected rank or incomplete checks')
        for phase in PHASES:
            require(set(row['windows'][phase]) == set(CASES), 'Missing copy variant')
            for window in row['windows'][phase].values():
                start, stop = window['start_ns'], window['stop_ns']
                values = window['device_us']
                require(type(start) is int and type(stop) is int and 0 < start < stop
                        and len(values) == SAMPLES and all(type(v) in (float, int)
                        and math.isfinite(v) and v > 0 for v in values), 'Invalid DMA samples')
    end = 0
    result = dict(soc='a2', world=WORLD, unit='us_per_2MiB', copies=COPIES, replays=SAMPLES,
                  warmups=WARM, observed_only=True, phases={})
    for phase, owner, case in schedule():
        windows = [r['windows'][phase][case] for r in rows]
        selected = windows if owner is None else [windows[owner]]
        require(min(w['start_ns'] for w in selected) >= end, 'Overlapping isolated windows or bad order')
        end = max(w['stop_ns'] for w in selected)
        if owner not in (None, WORLD-1):
            continue
        values = [w['device_us'] for w in windows]
        mid = [median(v) for v in values]
        spans = [w['stop_ns']-w['start_ns'] for w in windows]
        data = dict(p50_us=[round(x, 3) for x in mid],
                    p95_us=[round(sorted(v)[math.ceil(.95*SAMPLES)-1], 3) for v in values],
                    wall_us=[round(v/1000/SAMPLES/COPIES, 3) for v in spans],
                    slowest_p50=[r for r in range(WORLD) if mid[r] == max(mid)])
        if owner is None:
            # Host issue through completion is only a proxy, not a shared device clock.
            common = min(w['stop_ns'] for w in windows)-max(w['start_ns'] for w in windows)
            ratio = max(0, common) / max(spans)
            data.update(host_overlap_fraction=round(ratio, 5), overlap_insufficient=ratio < .5)
        result['phases'].setdefault(phase, {})[case] = data
    return result


def make_inputs(torch, stream, rank):
    shape = (COPIES, SIZE)
    a, b = [torch.empty(shape, dtype=torch.uint8, pin_memory=True) for _ in range(2)]
    require(a.data_ptr() != b.data_ptr() and a.is_pinned() and b.is_pinned(), 'Need distinct pinned inputs')
    expected = torch.empty(shape, dtype=torch.uint8)
    for j, block in enumerate((a, b, expected)):
        for i, row in enumerate(block):
            row.fill_(rank+1+i+16*j)
    local = expected.to('npu')
    dst = torch.empty_like(local)
    host = torch.empty_like(expected)
    ops = {}

    def setup(src, ref, capture):
        views = list(zip(dst.unbind(), src.unbind()))

        def copy():
            for d, s in views:
                d.copy_(s, non_blocking=True)

        def verify():
            host.copy_(dst)
            require(torch.equal(host, ref), 'DMA content mismatch')

        dst.zero_()
        copy()
        stream.synchronize()
        verify()
        if not capture:
            return copy, verify
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            copy()
        return graph.replay, verify

    for key in CASES:
        # A and its recapture share every pointer. B changes the source only.
        src = local if key == 'local2m' else b if key == 'graph2m_b' else a
        ops[key] = setup(src, expected if src is local else src, key != 'eager2m')
    events = [(torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True))
              for _ in range(SAMPLES)]
    for start, stop in events:
        start.record()
        stop.record()
    stream.synchronize()
    # Keep all three allocations alive across every replay, including graph-only B.
    return (a, b, local), dst, ops, events


def measure(torch, stream, rank, barrier):
    sources, dst, ops, events = make_inputs(torch, stream, rank)
    windows = {k: {} for k in PHASES}
    for phase, owner, case in schedule():
        active = owner in (None, rank)
        if active:
            fn, verify = ops[case]
            for _ in range(WARM):
                dst.zero_()
                fn()
            stream.synchronize()
            verify()
        barrier()
        if active:
            start_ns = perf_counter_ns()
            for a, b in events:
                dst.zero_()
                a.record()
                fn()
                b.record()
            stream.synchronize()
            stop_ns = perf_counter_ns()
        # Do not let an early finisher start D2H verification while a slow
        # worker is still in its measured burst.
        barrier()
        if active:
            verify()
            windows[phase][case] = dict(start_ns=start_ns, stop_ns=stop_ns,
                device_us=[a.elapsed_time(b)*1000/COPIES for a,b in events])
        # Keep warmups/verification from other ranks out of isolated windows.
        barrier()
    return windows


def worker():
    from board import classify
    import torch
    import torch_npu  # noqa: F401
    import torch.distributed as dist

    rank = int(os.environ['LOCAL_RANK'])
    torch.set_num_threads(1)
    require(torch.npu.device_count() == WORLD and 0 <= rank < WORLD, 'Expected eight visible devices')
    torch.npu.set_device(rank)
    require(classify(torch.npu.get_device_name(rank)) == 'a2', 'Expected 910B')
    torch.npu.config.allow_internal_format = True
    stream = torch.npu.Stream()
    torch.npu.set_stream(stream)
    # Gloo barriers do not issue NPU collectives while other workers are parked.
    dist.init_process_group(backend='gloo', timeout=timedelta(seconds=60))
    try:
        require(dist.get_world_size() == WORLD and dist.get_rank() == rank, 'Unexpected rank mapping')
        data = measure(torch, stream, rank, dist.barrier)
        with Path(f'/results/dma-{rank}.json').open('x') as f:
            json.dump(dict(rank=rank, soc='a2', checked=True, windows=data), f, allow_nan=False)
    finally:
        dist.destroy_process_group()


def command(a, root, dest, name):
    import host
    ids = host.devices(a.devices)
    image = host.choose_base('a2', a.base_image, '0.35')
    require(image.split('/')[-1] in ('vllm-ascend:v0.35.0rc1-openeuler', 'vllm-ascend:v0.35.0-openeuler'),
            'Expected A2 0.35 openEuler base')
    # Use the established offline quick-check entrypoint in a disposable copy.
    host.context(root)
    shutil.copyfile(__file__, root/'deploy/ascend/quick910.py')
    return [a.docker, 'run', '--rm', '--name', name, '--network=host', '--ipc=host', '--init',
            '--pull=never', '--ulimit', 'memlock=-1:-1', '-e', 'GLOO_SOCKET_IFNAME=lo',
            *host.runtime_flags(a, ids),
            '-v', f'{dest}:/results:rw', '-v', f'{root}:/source:ro', '--entrypoint', 'bash', image,
            '-ec', 'd=$(mktemp -d) && cp -R /source/. "$d" && '
                   'exec bash "$d"/deploy/ascend/inside.sh quick-check 8 a2']


def launch(a):
    dest = a.output.resolve()
    require(not dest.exists() and not a.output.is_symlink() and ':' not in str(dest), 'Use a fresh output')
    name = 'dsv41-dma-' + uuid.uuid4().hex[:12]
    with tempfile.TemporaryDirectory(prefix='dsv41-dma-') as tmp:
        cmd = command(a, Path(tmp), dest, name)
        dest.mkdir(mode=0o700, parents=True)
        with (dest/'engine.log').open('x') as log:
            try:
                subprocess.run(cmd, check=True, timeout=a.timeout, stdout=log, stderr=subprocess.STDOUT)
            except (KeyboardInterrupt, subprocess.TimeoutExpired):
                subprocess.run([a.docker, 'stop', '--time', '10', name], check=False, timeout=30)
                raise
    data = summarize([json.loads((dest/f'dma-{r}.json').read_text()) for r in range(WORLD)])
    text = json.dumps(data, allow_nan=False, indent=2)
    with (dest/'summary.json').open('x') as f:
        f.write(text+'\n')
    print(text)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    if Path(__file__).name == 'quick910.py':
        p.add_argument('--world', type=int, choices=[WORLD], required=True)
        p.add_argument('--soc', choices=['a2'], required=True)
        p.parse_args()
        worker()
    else:
        p.add_argument('--devices', required=True, help='Eight allocated IDs in the original order')
        p.add_argument('--output', type=Path, required=True)
        p.add_argument('--base-image', default=os.getenv('BASE_IMAGE'))
        p.add_argument('--runtime', choices=['auto', 'ascend', 'manual'], default='auto')
        p.add_argument('--docker', default='docker')
        p.add_argument('--timeout', type=int, default=300)
        args = p.parse_args()
        if not 1 <= args.timeout <= 600:
            p.error('Timeout must be between 1 and 600 seconds')
        launch(args)
