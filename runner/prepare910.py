"""Batch BS1 DSpark target slots on the existing preparation stream.

The builders still decide which caches are present and own the output views.
All addresses are local to this worker. No slot data is cached between steps.
"""
import os
import torch
import triton
import triton.language as tl


@triton.jit
def _prepare_slots(desc, SRC64: tl.constexpr, POS64: tl.constexpr,
                   CU64: tl.constexpr):
    i = tl.program_id(0) * 8
    sp = tl.load(desc+i)
    pp = tl.load(desc+i+1)
    cp = tl.load(desc+i+2)
    xy = tl.cast(tl.load(desc+i+3), tl.pointer_type(tl.int32))
    flat = tl.cast(tl.load(desc+i+4), tl.pointer_type(tl.int64))
    block = tl.load(desc+i+5)
    c2 = tl.load(desc+i+6)
    use_pos = tl.load(desc+i+7)
    j = tl.arange(0, 8)
    if SRC64:
        v = tl.load(tl.cast(sp, tl.pointer_type(tl.int64))+j, j<6, other=-1)
    else:
        v = tl.load(tl.cast(sp, tl.pointer_type(tl.int32))+j, j<6, other=-1).to(tl.int64)
    valid = v >= 0
    if c2 != 0:
        if CU64:
            last = tl.load(tl.cast(cp, tl.pointer_type(tl.int64))+1)
        else:
            last = tl.load(tl.cast(cp, tl.pointer_type(tl.int32))+1)
        valid = valid & (j<last) & ((v&1)==1)
        if use_pos != 0:
            if POS64:
                p = tl.load(tl.cast(pp, tl.pointer_type(tl.int64))+j, j<6, other=0)
            else:
                p = tl.load(tl.cast(pp, tl.pointer_type(tl.int32))+j, j<6, other=0)
            valid = valid & ((p&1)==1)
        v = v // 2
    tl.store(xy+2*j, tl.where(valid, v//block, -1), j<6)
    tl.store(xy+2*j+1, tl.where(valid, v%block, -1), j<6)
    tl.store(flat+j, tl.where(valid, v, -1), j<6)


def eligible(b, mode, full, capture):
    return (not capture and mode == full and not b.is_dummy and not b.has_prefill
            and b.num_reqs == b.num_reqs_after_padding == 1
            and b.num_tokens == b.num_tokens_after_padding == 6 and b.num_draft_tokens == 5)


def descriptor(args):
    src, pos, cu, xy, flat, size, block, ss, ys, ps, rows, reqs, c2, positions = args
    if ((size, ss, ys, rows, reqs) != (6, 1, 2, 6, 1) or block not in (64, 128)
            or (positions and ps != 1) or cu.numel() < 2 or cu.stride(0) != 1
            or xy.dtype != torch.int32 or flat.dtype != torch.int64
            or xy.shape != (6, 2) or flat.shape != (6,)
            or not xy.is_contiguous() or not flat.is_contiguous()):
        return None
    if src.device.type != 'npu' or any(x.device != src.device for x in (pos, cu, xy, flat)):
        return None
    kinds = (src.dtype, pos.dtype, cu.dtype)
    if not all(t in (torch.int32, torch.int64) for t in kinds):
        return None
    return (tuple(t == torch.int64 for t in kinds),
            (src.data_ptr(), pos.data_ptr(), cu.data_ptr(), xy.data_ptr(),
             flat.data_ptr(), block, int(c2), int(positions)))


class SlotBatch:
    def __init__(self, original):
        self.original = original
        self.launch = original[(1,)]
        self.last = self.table = None
        self.jobs = []
        self.stats = dict(eligible=0, joined=0, slots=0, checked=0, rebuilt=0, fallback=0)

    def __getitem__(self, grid):
        if grid != (1,):
            raise RuntimeError('Unexpected slot grid')
        return self.record

    def record(self, *args):
        self.jobs.append(args)

    def replay(self, check):
        self.stats['eligible'] += 1
        jobs = self.jobs
        entries = [descriptor(a) for a in jobs]
        if (not entries or None in entries or len({k for k, _ in entries}) != 1 or
                len({row[3] for _, row in entries}) != len(entries) or
                len({row[4] for _, row in entries}) != len(entries)):
            for args in jobs:
                self.launch(*args)
            self.stats['fallback'] += 1
            return
        if entries != self.last:
            self.table = torch.tensor([r for _, r in entries], dtype=torch.int64, device=jobs[0][0].device)
            self.last = entries
            self.stats['rebuilt'] += 1
            check = True
        if check:
            for args in jobs:
                self.launch(*args)
            refs = [(a, a.clone()) for job in jobs for a in job[3:5]]
            for a, _ in refs:
                a.fill_(-777)
        _prepare_slots[(len(jobs),)](self.table, *entries[0][0])
        if check:
            for i, (actual, ref) in enumerate(refs):
                if not torch.equal(actual, ref):
                    raise RuntimeError(('T6 slot mismatch', i//2, 'flat' if i%2 else 'xy'))
            self.stats['checked'] += 1
        self.stats['joined'] += 1
        self.stats['slots'] += len(jobs)

    def report(self):
        result = self.stats.copy()
        self.stats = dict.fromkeys(result, 0)
        return result


def attach(r, check=False):
    from vllm.config import CUDAGraphMode
    import slot910
    state = r.model_state
    if (getattr(state, 'device_metadata', None) is not None
            or getattr(state, 'decoder_replay_state', None) is not None
            or getattr(state, 'pcp_manager', None) is not None or os.getenv('LX_SLOT_CHECK') == '1'):
        raise RuntimeError('T6 slot probe requires synchronous local metadata construction')
    native = state.prepare_attn
    batch = SlotBatch(slot910._slot_pair)

    batch.check = check

    def prepare(b, mode, *args, **kw):
        capture = kw.get('for_capture', args[4] if len(args)>4 else False)
        if not eligible(b, mode, CUDAGraphMode.FULL, capture):
            return native(b, mode, *args, **kw)
        if torch.npu.is_current_stream_capturing() or slot910._slot_pair is not batch.original:
            raise RuntimeError('Nested T6 slot batching')
        # These cache views are first consumed by the subsequent model forward.
        # Keep the original views and their sources live through the single launch.
        slot910._slot_pair = batch
        try:
            result = native(b, mode, *args, **kw)
        finally:
            slot910._slot_pair = batch.original
        try:
            batch.replay(batch.check)
        finally:
            batch.jobs.clear()
        return result

    state.prepare_attn = prepare
    return batch, native


def switch(worker, mode):
    if mode in ("cpu-on", "cpu-off"):
        return host_timing(worker, mode == "cpu-on")
    # A paired session shares the audited Fused metadata addresses. Only the
    # front end and live table reads switch between separate and single issue.
    requested = mode
    paired = mode.startswith('pair-')
    if paired:
        mode = mode.removeprefix('pair-')
        if mode not in ('check-single', 'check-fused', 'single', 'fused'):
            raise ValueError('Unexpected paired T6 mode')
    if mode not in ('off', 'slots', 'check', 'front','check-front','graph','check-graph','fused','check-fused','joined','check-joined','single','check-single','lookup','check-lookup'):
        raise ValueError('Unknown T6 preparation mode')
    check = mode.startswith('check')
    lookup = mode in ('lookup', 'check-lookup')
    single = lookup or mode in ('single', 'check-single')
    joined = single or mode in ('joined', 'check-joined')
    fused = joined or mode in ('fused', 'check-fused')
    graph = fused or mode in ('graph','check-graph')
    front = graph or mode in ('front','check-front')
    r = worker.model_runner
    state = r.model_state
    session = getattr(r, '_lx_t6_session', None)
    if session is None and mode != 'off':
        if not check:
            raise RuntimeError('T6 preparation requires an audit before timing')
        if paired and mode != 'check-single':
            raise RuntimeError('Paired T6 preparation starts with the single audit')
        if graph:
            from prepare_graph910 import Graph
            batch = Graph(r, check, fused=fused)
            native = batch.native
            state.prepare_attn = batch.prepare
        else:
            batch, native = attach(r, check)
        if front:
            from prepare_input910 import Front
            batch.front = Front(r, batch)
        if single:
            from prepare_single910 import Single
            batch.packet = Single(r, batch)
        elif joined:
            from prepare_joined910 import Joined
            batch.packet = Joined(r, batch)
        if lookup:
            from prepare_lookup910 import Lookup
            batch.lookup = Lookup(batch.front)
        batch.variant = (front, graph, fused, joined, single)
        batch.paired = paired
        batch.audits = set()
        session = r._lx_t6_session = (batch, native, state.prepare_attn)
    if session is not None:
        batch, native, prepare = session
        if mode != 'off' and paired != batch.paired:
            raise RuntimeError('T6 session type changed')
        if paired:
            if check:
                batch.audits.add(mode.removeprefix('check-'))
            elif batch.audits != {'single', 'fused'}:
                raise RuntimeError('Both T6 audits must precede paired timing')
        elif mode != 'off' and batch.variant != (front, graph, fused, joined, single):
            raise RuntimeError('T6 variant changed within one session')
        state.prepare_attn = native if mode == 'off' else prepare
        if hasattr(batch, 'front'):
            batch.front.reset(front)
        if hasattr(batch, 'packet'):
            batch.packet.reset(joined)
            batch.packet_active = joined
        if hasattr(batch, 'lookup'):
            batch.lookup.reset(lookup)
        elif lookup:
            raise RuntimeError('T6 lookup requires its own initial audit')
        batch.check = check
        batch.report()
        r._lx_t6_batch = batch if mode != 'off' else None
    return requested


def host_timing(worker, enabled):
    """Post-run only. Never synchronize a device to measure a host call."""
    from resource import getrusage, RUSAGE_THREAD
    from time import perf_counter_ns, thread_time_ns
    r = worker.model_runner
    state = r.model_state
    hooks = getattr(r, '_lx_prepare_cpu', ())
    if not enabled:
        for obj, attr, original in reversed(hooks):
            setattr(obj, attr, original)
        r._lx_prepare_cpu = []
        return 'cpu-off'
    if hooks:
        raise RuntimeError('Nested T6 timing')
    r._lx_prepare_cpu = []

    def timed(fn, name):
        def run(*args, **kw):
            row = r._lx_rows[-1]
            if (row['t'], row['k'], row['new']) != (6, 5, 0):
                return fn(*args, **kw)
            before = getrusage(RUSAGE_THREAD)
            cpu = thread_time_ns()
            start = perf_counter_ns()
            result = fn(*args, **kw)
            wall, elapsed = perf_counter_ns()-start, thread_time_ns()-cpu
            after = getrusage(RUSAGE_THREAD)
            entry = row.setdefault('prepare_cpu', {})
            if name in entry:
                raise RuntimeError('Repeated preparation phase '+name)
            entry[name] = (wall, elapsed, after.ru_minflt-before.ru_minflt,
                           after.ru_majflt-before.ru_majflt, after.ru_nvcsw-before.ru_nvcsw,
                           after.ru_nivcsw-before.ru_nivcsw)
            return result
        return run
    phases = [(r,'prepare_inputs','inputs'), (r,'prepare_attn','tables'),
              (state,'prepare_attn','metadata'), (state,'prepare_engram_inputs','engram')]
    # ModelState defers the actual hash/UVA/gather until the forward context.
    if hasattr(state, 'prepare_engram'):
        phases.append((state,'prepare_engram','lookup'))
    for obj, attr, name in phases:
        fn = getattr(obj, attr)
        r._lx_prepare_cpu.append((obj, attr, fn))
        setattr(obj, attr, timed(fn, name))
    return 'cpu-on'
