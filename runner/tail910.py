"""Small-query RoPE lookup and four-stream mHC head for vLLM-Ascend 0.35."""
from functools import wraps

import torch
import triton
import triton.language as tl

_tables = {}
_used = set()
_checked = set()
_captured = set()


@triton.jit
def _rope_get(pos, cos, sin, out_c, out_s, C: tl.constexpr, S: tl.constexpr,
              ROWS: tl.constexpr):
    i = tl.program_id(0)
    j = tl.arange(0, 64)
    # The DSA metadata builder supplies nonnegative positions below max_model_len.
    # Keep an invalid index from becoming an out-of-range pointer.
    r = tl.load(pos+i)
    valid = (r >= 0) & (r < ROWS)
    tl.device_assert(valid, "position outside RoPE table")
    offset = tl.where(valid, r, 0).to(tl.int32)
    c = tl.load(cos+offset*C+j)
    s = tl.load(sin+offset*S+j)
    tl.store(out_c+i*64+j, c)
    tl.store(out_s+i*64+j, s)


@triton.jit
def _collapse_end(x, p, y):
    pid = tl.program_id(0)
    t = pid // 5
    ix = (pid % 5)*1024 + tl.arange(0, 1024)
    ptr = x+t*20480+ix
    q = p+t*4
    a = tl.load(ptr).to(tl.float32)*tl.load(q)
    b = tl.load(ptr+5120).to(tl.float32)*tl.load(q+1)
    c = tl.load(ptr+10240).to(tl.float32)*tl.load(q+2)
    d = tl.load(ptr+15360).to(tl.float32)*tl.load(q+3)
    # Reassociation can change BF16 tokens at a rounding boundary.
    tl.store(y+t*5120+ix, (((a+b)+c)+d).to(tl.bfloat16))


def project(x, p):
    y = x.new_empty((len(x), 5120))
    _collapse_end[(len(x)*5,)](x, p, y)
    return y


def lookup(positions, c, s, a, b):
    _rope_get[(len(positions),)](positions, c, s, a, b, c.stride(0), s.stride(0), c.size(0))


def compatible(pos, c, s, a, b):
    if (pos.ndim != 1 or pos.size(0) not in (5, 6) or not pos.is_contiguous()
            or pos.dtype not in (torch.int32, torch.int64)):
        return False
    if not all(v.device == pos.device and v.ndim == 4 and v.shape[1:] == (1, 1, 64)
               and v.dtype == torch.float32 and v.stride(-1) == 1 for v in (c, s, a, b)):
        return False
    if c.size(0) != s.size(0) or not all(v.size(0) > 0 and v.stride(0) >= 64
                                         and v.size(0)*v.stride(0) < 2**31 for v in (c, s)):
        return False
    return all(v.size(0) == len(pos) and v.is_contiguous() for v in (a, b))


def rope_wrapper(rope):
    original = rope.get_cos_and_sin_dsa
    state = rope._ROPE_STATE

    @wraps(original)
    def get(positions, use_cache=False, draft_index=None, layer_names=None):
        def fallback():
            return original(positions, use_cache=use_cache, draft_index=draft_index, layer_names=layer_names)

        if not (use_cache and draft_index is None and layer_names is None
                and isinstance(positions, torch.Tensor) and positions.device.type == 'npu'
                and positions.ndim == 1 and positions.numel() in (5, 6)
                and not torch.npu.is_current_stream_capturing()):
            return fallback()
        n = positions.numel()
        jobs = []
        result = {}
        for key, groups in state.registry_summary.items():
            if key not in state.full_rope_cache:
                continue
            result[key] = {}
            if 'default' not in groups:
                continue
            buffers = state.runtime_buffer.get(key, {}).get('default')
            if buffers is None:
                continue
            cached = state.runtime_views.get((key, 'default', None))
            if (cached is None or cached[0] is not buffers[0] or cached[1] is not buffers[1]
                    or n not in cached[2]):
                # Let the original own view creation, invalidation and eviction.
                return fallback()
            dst = cached[2][n]
            c, s = state.full_rope_cache[key]
            if not compatible(positions, c, s, *dst):
                return fallback()
            jobs.append((c, s, *dst))
            result[key]['default'] = dst
        if len(jobs) != 2:
            return fallback()
        # Verify each new table/view combination against the native gather
        # before using it. No host copies or value tests in steady state.
        signature = tuple(tuple(id(x) for x in job) for job in jobs)
        if _tables.get(n) != signature:
            fallback()
            expected = [(a.cpu(), b.cpu()) for _, _, a, b in jobs]
            for (c, s, a, b), (ref_c, ref_s) in zip(jobs, expected):
                lookup(positions, c, s, a, b)
                if not torch.equal(ref_c, a.cpu()) or not torch.equal(ref_s, b.cpu()):
                    raise RuntimeError('RoPE lookup differs from native gather')
            _tables[n] = signature
        else:
            for job in jobs:
                lookup(positions, *job)
            _used.add(n)
        return rope.RopeDataProxy(result, is_cos=True), rope.RopeDataProxy(result, is_cos=False)
    return get


def collapse_wrapper(original):
    @wraps(original)
    def collapse(x, pre_mix):
        if not (isinstance(x, torch.Tensor) and isinstance(pre_mix, torch.Tensor)
                and x.device.type == 'npu' and x.device == pre_mix.device and x.ndim == 3
                and len(x) in (5, 6) and x.shape[1:] == (4, 5120) and x.dtype == torch.bfloat16
                and pre_mix.dtype == torch.float32 and pre_mix.shape == (len(x), 4)
                and x.is_contiguous() and pre_mix.is_contiguous()):
            return original(x, pre_mix)
        n = len(x)
        capture = torch.npu.is_current_stream_capturing()
        if capture and n not in _checked:
            raise RuntimeError('Warm up mHC collapse before capture')
        y = project(x, pre_mix)
        if capture:
            _captured.add(n)
        elif n not in _checked:
            if not torch.equal(original(x, pre_mix).cpu(), y.cpu()):
                raise RuntimeError('mHC collapse differs from native sum')
            _checked.add(n)
        return y
    return collapse


def coverage():
    return dict(rope_checked=sorted(_tables), rope_used=sorted(_used),
                head_checked=sorted(_checked), head_captured=sorted(_captured))


def install():
    from vllm_ascend.ops import rope_dsv4
    from vllm_ascend.attention import dsa_v41
    from vllm_ascend.models.deepseek_v41.model import DeepseekV41DecoderLayer as Layer
    if dsa_v41.get_cos_and_sin_dsa is not rope_dsv4.get_cos_and_sin_dsa:
        raise RuntimeError('Unexpected 0.35 DSA rotary lookup')
    dsa_v41.get_cos_and_sin_dsa = rope_wrapper(rope_dsv4)
    Layer.hc_collapse = staticmethod(collapse_wrapper(Layer.hc_collapse))
