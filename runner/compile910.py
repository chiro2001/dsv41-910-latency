"""Opt-in 0.35 dummy diagnostic. Never collect the full model for op_compiler."""
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import tempfile
import time

TARGET = re.compile(r'DynamicQuant_bfloat16_ND_6_5120_[0-9]+\.json')
LIMIT = 60


def configure(options):
    mode = os.environ['DSV41_COMPILE_PROBE']
    if mode not in ('observe', 'static', 'control', 'one') or options['load_format'] != 'dummy':
        raise ValueError('compile probe requires dummy')
    if mode in ('static', 'one'):
        if os.environ.get('VLLM_DISABLE_COMPILE_CACHE') != '1':
            raise ValueError('refuse cached run packages')
        options['additional_config']['ascend_compilation_config'] = dict(
            enable_static_kernel=True, enable_super_kernel=False, enable_npugraph_ex=False)
    os.environ['LX_PATCH'] += ',compile910'


def run_timed(cmd):
    proc = subprocess.Popen(cmd, start_new_session=True)
    try:
        return proc.wait(timeout=LIMIT)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait()
        return 'timeout'


def compile_one(root, chosen, compiler, device, force):
    files = list(Path(chosen).glob('*.json'))
    if len(files) != 1 or not TARGET.fullmatch(files[0].name) or not compiler:
        return 'refused'
    with tempfile.TemporaryDirectory(dir=root) as only:
        shutil.copyfile(files[0], Path(only) / files[0].name)
        cmd = [compiler, '-p', only, '-v', device, '-j', '1', '-o', str(root)]
        return run_timed(cmd + (['-f', 'true'] if force else []))


def restrict_static(worker_rank, emit):
    import torch
    import torch_npu
    from npugraph_ex._acl_concrete_graph import static_kernel as sk
    from vllm_ascend.ascend_config import get_ascend_config
    cfg = get_ascend_config().ascend_compilation_config
    if (not sk._use_process_isolation or not cfg.enable_static_kernel
            or cfg.enable_super_kernel or cfg.enable_npugraph_ex):
        raise RuntimeError('isolated static compilation unavailable')
    original = sk.compile_static_kernel
    compiler = shutil.which('op_compiler')
    attempted = False

    def limited(result_root, chosen_dir, rank=None, config=None):
        nonlocal attempted
        if attempted or worker_rank != 0:
            return False
        attempted = True
        start = time.monotonic()
        status = compile_one(result_root, chosen_dir, compiler, torch_npu.npu.get_device_name(),
                             torch_npu.npu.utils._is_gte_cann_version('9.0.0', module='CANN'))
        emit('compiler', status=status, seconds=round(time.monotonic() - start, 3))
        return status == 0

    reselect = torch_npu.npu._aclnn_reselect_static_kernel_with_path

    selected = False

    def track(*args, **kwargs):
        nonlocal selected
        result = reselect(*args, **kwargs)
        selected = True
        emit('reselected')
        return result

    # vLLM falls back to ordinary warmup if its full forward callback did
    # not run. Do the single-op dump before capture, never inside that callback.
    sk.compile_static_kernel = lambda *args, **kwargs: None
    sk.static_compile = limited
    torch_npu.npu._aclnn_reselect_static_kernel_with_path = track
    if torch.npu.is_current_stream_capturing():
        raise RuntimeError('too late for static compilation')
    x = torch.arange(6 * 5120, device='npu').view(6, 5120)
    x = ((x % 251) - 125).to(torch.bfloat16)
    ref = torch_npu.npu_dynamic_quant(x)
    torch.npu.synchronize()

    def sample():
        # torch-npu captures the dump in its own temporary graph.
        torch_npu.npu_dynamic_quant(x)

    original(sample, config=dict(force_eager=True, static_kernel_compile=True,
                                 disable_static_kernel_compile_cache=True,
                                 super_kernel_optimize=False, static_kernel_compile_jobs=1))
    if not selected:
        raise RuntimeError('no process-local static package reselected')
    out = torch_npu.npu_dynamic_quant(x)
    if not all(torch.equal(a, b) for a, b in zip(ref, out)):
        raise RuntimeError('DynamicQuant output or scale mismatch')
    emit('sample_equal')


def install():
    import torch.distributed as dist
    rank = dist.get_rank()
    mode = os.environ['DSV41_COMPILE_PROBE']

    def emit(event, **data):
        print('LX_COMPILE ' + json.dumps(dict(rank=rank, mode=mode, event=event, **data),
                                         separators=(',', ':')), flush=True)

    if mode in ('static', 'one'):
        restrict_static(rank, emit)
    if mode in ('control', 'one'):
        emit('installed', listener=False)
        return
    from triton import knobs
    import trace910
    prev = knobs.compilation.listener
    fetch = trace910.fetch
    entries = []
    seq = 0

    def listener(**kw):
        src = getattr(kw['src'], 'fn', None)
        entries.append((time.perf_counter_ns(), kw['cache_hit'], kw['times'].total,
                        getattr(src, '__name__', 'unknown')))
        if prev is not None:
            prev(**kw)

    def report(*args, **kwargs):
        nonlocal seq
        result = fetch(*args, **kwargs)
        batch = entries[:]
        del entries[:len(batch)]
        misses = [(end, us, name) for end, hit, us, name in batch if not hit]
        rows = result['rows']
        origin = rows[0]['ns'] if rows else None
        stats = dict(seq=seq, active=knobs.compilation.listener is listener,
             hits=len(batch)-len(misses), misses=len(misses),
             hit_us=sum(us for _, hit, us, _ in batch if hit),
             miss_us=sum(us for _, us, _ in misses))
        result['compiler'] = dict(stats, calls=[
            dict(end_ns=end-origin if origin is not None else None, hit=hit, us=us, name=name)
            for end, hit, us, name in batch])
        emit('fetch', **stats)
        seq += 1
        return result

    knobs.compilation.listener = listener
    trace910.fetch = report
    emit('installed')
