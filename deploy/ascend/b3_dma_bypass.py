"""A2 fast zero-weight probe: test H2D bypasses under HostUvaBuffer pressure.

Compares pin_before, pin_after (reproducing 06F/06I dma2m), acl_host_dma,
reg_dma, uva_kernel (bypassing aclrtMemcpyAsync via Triton UVA load), and
local2m across all 8 ranks in one process (<60s, no model/weights).
"""
import argparse
from contextlib import ExitStack
import ctypes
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
CASES = ('pin_before', 'pin_after', 'pin_18k', 'acl_host_dma', 'reg_dma', 'uva_kernel', 'local2m', 'vec_local2m')
SMALL_SIZE = 18432
ACL_MEMCPY_H2D = 1


def summarize(rows):
    require(len(rows) == WORLD, 'Incomplete ranks')
    for rank, row in enumerate(rows):
        require(row['rank'] == rank and row['soc'] == 'a2' and row['checked'] is True
                and set(row['cases']) == set(CASES), 'Unexpected rank or incomplete cases')
        for case, window in row['cases'].items():
            values = window['device_us']
            require(len(values) == SAMPLES and all(type(v) in (float, int)
                    and math.isfinite(v) and v > 0 for v in values), f'Invalid samples in {case}')
    out = dict(soc='a2', world=WORLD, unit='us_per_2MiB', copies=COPIES, replays=SAMPLES,
               warmups=WARM, observed_only=True, cases={})
    for case in CASES:
        vals = [r['cases'][case]['device_us'] for r in rows]
        p50 = [round(median(v), 2) for v in vals]
        p95 = [round(sorted(v)[math.ceil(0.95 * SAMPLES) - 1], 2) for v in vals]
        mx = [round(max(v), 2) for v in vals]
        spikes = {str(r): sum(1 for x in vals[r] if x >= 1000.0) for r in range(WORLD)
                  if any(x >= 1000.0 for x in vals[r])}
        out['cases'][case] = dict(p50_us=p50, p95_us=p95, max_us=mx,
                                  slowest_rank=max(range(WORLD), key=lambda r: p50[r]),
                                  spikes_ge_1ms=spikes)
    if all('uva_pair_p50_us' in r for r in rows):
        out['uva_pair_p50_us'] = [round(r['uva_pair_p50_us'], 2) for r in rows]
    return out


def make_copy_kernels():
    from vllm.triton_utils import tl, triton

    @triton.jit
    def _uva_copy_2m_kernel(src_addr_ptr, dst_ptr, n_i32, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        n_progs = tl.num_programs(0)
        base = tl.load(src_addr_ptr).to(tl.pointer_type(tl.int32))
        total_tiles = tl.cdiv(n_i32, BLOCK)
        for tile in range(pid, total_tiles, n_progs):
            off = tile * BLOCK + tl.arange(0, BLOCK)
            mask = off < n_i32
            val = tl.load(base + off, mask=mask)
            tl.store(dst_ptr + off, val, mask=mask)

    @triton.jit
    def _vec_local_copy_2m_kernel(src_ptr, dst_ptr, n_i32, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        n_progs = tl.num_programs(0)
        total_tiles = tl.cdiv(n_i32, BLOCK)
        for tile in range(pid, total_tiles, n_progs):
            off = tile * BLOCK + tl.arange(0, BLOCK)
            mask = off < n_i32
            val = tl.load(src_ptr + off, mask=mask)
            tl.store(dst_ptr + off, val, mask=mask)

    return _uva_copy_2m_kernel, _vec_local_copy_2m_kernel


def measure(torch, stream, rank, barrier):
    from hostpath910 import ordinary_like, registered_range, PAIRS
    from vllm_ascend.models.deepseek_v41.engram.npu import (
        HostUvaBuffer, _host_library, gather_dequantize_host_uva)
    from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton

    init_device_properties_triton()
    uva_copy_kernel, vec_local_kernel = make_copy_kernels()
    lib = _host_library()
    memcpy_lib = ctypes.CDLL('libascendcl.so')
    memcpy_lib.aclrtMemcpyAsync.argtypes = [
        ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t,
        ctypes.c_int, ctypes.c_void_p]
    memcpy_lib.aclrtMemcpyAsync.restype = ctypes.c_int

    device = torch.device('npu', rank)
    shape = (COPIES, SIZE)
    total_bytes = COPIES * SIZE

    # 1. Allocate pin_before BEFORE any HostUvaBuffer pressure.
    pin_before = torch.empty(shape, dtype=torch.uint8, pin_memory=True)
    require(pin_before.is_pinned(), 'Expected pinned pin_before')
    for i, row in enumerate(pin_before):
        row.fill_((rank + 1 + i) & 0xFF)

    with ExitStack() as cleanup:
        # 2. Allocate 06F/06I-class HostUvaBuffer tables (~216 MiB) to mirror engine pressure.
        owner = torch.nn.Module()
        per_head = 16384
        rows = 3 * per_head
        tables = []
        rng = torch.Generator().manual_seed(667 + rank)
        for layer in range(2):
            pair = []
            for key, width, dtype in (('codes', 256, torch.int8), ('scales', 8, torch.float32)):
                buf = HostUvaBuffer((rows, width), dtype, device, f'uva_{key}{layer}', owner)
                cleanup.callback(buf.close)
                if key == 'codes':
                    buf.tensor.random_(-32, 32, generator=rng)
                else:
                    buf.tensor.random_(1, 5, generator=rng).mul_(0.25)
                pair.append(buf)
            tables.append(pair)

        # 3. Allocate pin_after AFTER HostUvaBuffer (exact 06F/06I dma2m pattern).
        pin_after = torch.empty(shape, dtype=torch.uint8, pin_memory=True)
        require(pin_after.is_pinned(), 'Expected pinned pin_after')
        for i, row in enumerate(pin_after):
            row.fill_((rank + 17 + i) & 0xFF)

        # 4. Allocate aclrtMallocHost buffer (bypasses PyTorch pin_memory allocator).
        acl_ptr = ctypes.c_void_p()
        rc = lib.aclrtMallocHost(ctypes.byref(acl_ptr), total_bytes, 0)
        require(rc == 0 and acl_ptr.value, f'aclrtMallocHost failed rc={rc}')
        cleanup.callback(lambda: lib.aclrtFreeHost(acl_ptr))
        acl_ref = torch.empty(shape, dtype=torch.uint8)
        for i, row in enumerate(acl_ref):
            row.fill_((rank + 33 + i) & 0xFF)
        ctypes.memmove(acl_ptr.value, acl_ref.data_ptr(), total_bytes)

        # 5. Allocate 64 KiB-aligned ordinary CPU memory registered via aclrtHostRegisterV2
        #    for both reg_dma (aclrtMemcpyAsync) and uva_kernel (Triton UVA load).
        reg_ref = torch.empty(shape, dtype=torch.uint8)
        for i, row in enumerate(reg_ref):
            row.fill_((rank + 49 + i) & 0xFF)
        reg_cpu = ordinary_like(reg_ref, True)
        reg_block = registered_range(reg_cpu, device, cleanup)
        reg_uva_ptrs = [
            torch.tensor([int(reg_block.ptrs[0].item()) + i * SIZE], dtype=torch.int64, device=device)
            for i in range(COPIES)]

        # 6. Local device control.
        local_ref = torch.empty(shape, dtype=torch.uint8)
        for i, row in enumerate(local_ref):
            row.fill_((rank + 65 + i) & 0xFF)
        local_src = local_ref.to(device)
        local_src_i32 = local_src.view(torch.int32).view(COPIES, SIZE // 4)
        dst = torch.empty_like(local_src)
        dst_i32 = dst.view(torch.int32).view(COPIES, SIZE // 4)
        host_chk = torch.empty(shape, dtype=torch.uint8)

        def capture_graph(run_fn, ref, width=SIZE):
            def verify():
                host_chk[:, :width].copy_(dst[:, :width])
                require(torch.equal(host_chk[:, :width], ref[:, :width]), 'Content mismatch')
            dst.zero_()
            run_fn()
            stream.synchronize()
            verify()
            g = torch.npu.NPUGraph()
            with torch.npu.graph(g, stream=stream):
                run_fn()
            return g.replay, verify

        def make_torch_copy(src, width=SIZE):
            views = [(dst[i, :width], src[i, :width]) for i in range(COPIES)]
            def run():
                for d, s in views:
                    d.copy_(s, non_blocking=True)
            return run

        def make_acl_copy(base_ptr):
            dst_ptrs = [dst[i].data_ptr() for i in range(COPIES)]
            src_ptrs = [base_ptr + i * SIZE for i in range(COPIES)]
            def run():
                sptr = stream.npu_stream
                for dp, sp in zip(dst_ptrs, src_ptrs):
                    rc = memcpy_lib.aclrtMemcpyAsync(dp, SIZE, sp, SIZE, ACL_MEMCPY_H2D, sptr)
                    require(rc == 0, f'aclrtMemcpyAsync failed rc={rc}')
            return run

        def make_uva_copy():
            n_i32 = SIZE // 4
            def run():
                for i in range(COPIES):
                    uva_copy_kernel[(40,)](reg_uva_ptrs[i], dst_i32[i], n_i32, BLOCK=4096)
            return run

        def make_vec_local_copy():
            n_i32 = SIZE // 4
            def run():
                for i in range(COPIES):
                    vec_local_kernel[(40,)](local_src_i32[i], dst_i32[i], n_i32, BLOCK=4096)
            return run

        ops = {
            'pin_before': capture_graph(make_torch_copy(pin_before), pin_before),
            'pin_after': capture_graph(make_torch_copy(pin_after), pin_after),
            'pin_18k': capture_graph(make_torch_copy(pin_after, SMALL_SIZE), pin_after, SMALL_SIZE),
            'acl_host_dma': capture_graph(make_acl_copy(acl_ptr.value), acl_ref),
            'reg_dma': capture_graph(make_acl_copy(reg_cpu.data_ptr()), reg_ref),
            'uva_kernel': capture_graph(make_uva_copy(), reg_ref),
            'local2m': capture_graph(make_torch_copy(local_src), local_ref),
            'vec_local2m': capture_graph(make_vec_local_copy(), local_ref),
        }

        events = [(torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True))
                  for _ in range(SAMPLES)]
        for a, b in events:
            a.record(); b.record()
        stream.synchronize()

        results = {}
        for case in CASES:
            fn, verify = ops[case]
            for _ in range(WARM):
                dst.zero_()
                fn()
            stream.synchronize()
            verify()
            barrier()
            start_ns = perf_counter_ns()
            for a, b in events:
                dst.zero_()
                a.record()
                fn()
                b.record()
            stream.synchronize()
            stop_ns = perf_counter_ns()
            barrier()
            verify()
            results[case] = dict(
                start_ns=start_ns, stop_ns=stop_ns,
                device_us=[a.elapsed_time(b) * 1000.0 / COPIES for a, b in events])
            barrier()

        # Quick uva_pair control on the same HostUvaBuffer tables.
        start_h = rank * 3
        first_r = rank * rows
        gen = torch.Generator().manual_seed(4535 + rank)
        ids = torch.randint(per_head, (PAIRS, 6, 2, 24), generator=gen, dtype=torch.int32)
        ids.add_(torch.arange(24, dtype=torch.int32) * per_head)
        ids_d = ids.to(device)
        out_u = torch.empty((PAIRS, 2, 18, 256), dtype=torch.bfloat16, device=device)

        def run_uva():
            for i in range(PAIRS):
                for layer, pair in enumerate(tables):
                    gather_dequantize_host_uva(
                        *pair, ids_d[i, :, layer, :], head_start=start_h,
                        local_heads=3, pad_heads=3, vocab_start=first_r,
                        vocab_end=first_r + rows, output=out_u[i, layer])

        run_uva(); stream.synchronize()
        g_uva = torch.npu.NPUGraph()
        with torch.npu.graph(g_uva, stream=stream):
            run_uva()
        for _ in range(WARM):
            g_uva.replay()
        stream.synchronize()
        barrier()
        for a, b in events:
            a.record(); g_uva.replay(); b.record()
        stream.synchronize()
        uva_p50 = median(a.elapsed_time(b) * 1000.0 / PAIRS for a, b in events)
        barrier()
        return results, uva_p50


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
    dist.init_process_group(backend='gloo', timeout=timedelta(seconds=90))
    try:
        require(dist.get_world_size() == WORLD and dist.get_rank() == rank, 'Unexpected rank mapping')
        cases, uva_p50 = measure(torch, stream, rank, dist.barrier)
        with Path(f'/results/bypass-{rank}.json').open('x') as f:
            json.dump(dict(rank=rank, soc='a2', checked=True, cases=cases,
                           uva_pair_p50_us=uva_p50), f, allow_nan=False)
    finally:
        dist.destroy_process_group()


def command(a, root, dest, name):
    import host
    ids = host.devices(a.devices)
    image = host.choose_base('a2', a.base_image, '0.35')
    require(image.split('/')[-1] in ('vllm-ascend:v0.35.0rc1-openeuler', 'vllm-ascend:v0.35.0-openeuler'),
            'Expected A2 0.35 openEuler base')
    host.context(root)
    shutil.copyfile(__file__, root / 'deploy/ascend/quick910.py')
    return [a.docker, 'run', '--rm', '--name', name, '--network=host', '--ipc=host', '--init',
            '--pull=never', '--ulimit', 'memlock=-1:-1', '-e', 'GLOO_SOCKET_IFNAME=lo',
            *host.runtime_flags(a, ids),
            '-v', f'{dest}:/results:rw', '-v', f'{root}:/source:ro', '--entrypoint', 'bash', image,
            '-ec', 'd=$(mktemp -d) && cp -R /source/. "$d" && '
                   'exec bash "$d"/deploy/ascend/inside.sh quick-check 8 a2']


def launch(a):
    dest = a.output.resolve()
    require(not dest.exists() and not a.output.is_symlink() and ':' not in str(dest), 'Use a fresh output')
    name = 'dsv41-dmabypass-' + uuid.uuid4().hex[:12]
    with tempfile.TemporaryDirectory(prefix='dsv41-dmabypass-') as tmp:
        cmd = command(a, Path(tmp), dest, name)
        dest.mkdir(mode=0o700, parents=True)
        with (dest / 'engine.log').open('x') as log:
            try:
                subprocess.run(cmd, check=True, timeout=a.timeout, stdout=log, stderr=subprocess.STDOUT)
            except (KeyboardInterrupt, subprocess.TimeoutExpired):
                subprocess.run([a.docker, 'stop', '--time', '10', name], check=False, timeout=30)
                raise
    data = summarize([json.loads((dest / f'bypass-{r}.json').read_text()) for r in range(WORLD)])
    text = json.dumps(data, allow_nan=False, indent=2)
    with (dest / 'summary.json').open('x') as f:
        f.write(text + '\n')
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
