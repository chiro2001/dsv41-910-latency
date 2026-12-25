"""Single-request Ascend 910 V4.1 QLI scheduling, independent of QKV and metadata.

Keep native C1 candidate operators. The non-equivalent dense comparison is
isolated in bench_index.py. See candidate910.py for the CPU counterexample.
"""
from __future__ import annotations

from dataclasses import dataclass
import os

import torch

from .candidate910 import all_selected


@dataclass(frozen=True)
class Options:
    prep: str
    parallel: bool
    sort: bool
    c2_all: bool
    check: bool

    @classmethod
    def read(cls, cap):
        prep = os.getenv("LX_INDEX_PREP", "native")
        if prep not in ("old", "native", "quant", "fused"):
            raise ValueError("LX_INDEX_PREP must be old, native, quant or fused")
        # Never trigger this shortcut based on a runtime position read.
        return cls(prep, os.getenv("LX_INDEX_PARALLEL", "1") == "1",
                   os.getenv("LX_INDEX_SORT", "0") == "1",
                   all_selected(cap, 2) and os.getenv("LX_INDEX_C2", "1") == "1",
                   os.getenv("LX_INDEX_CHECK", "0") == "1")


def _eligible(impl, attn):
    role = impl.role
    if not role.has_long_context or not role.is_index_source or impl.use_deepselect_indexer:
        return False
    index = attn.indexer
    return (index.packed_cache_ops is None and index.fused_prologue_qw is None and
            (index.n_heads, index.width, index.rope_width, index.index_topk) == (32, 128, 64, 512) and
            role.compress_ratio in (1, 2))


def project(prepared_cls, index, x, qr, cos, sin, mode):
    """Apply the index query only. The main QKV schedule does not change."""
    q = index.project_query(qr)
    if mode == "native":
        weights = index.project_weights(x).to(torch.float16)
        index.apply_query_rope(q, cos, sin)
        q8, qs = index.quantize_query(q)
    else:
        from .index_kernels910 import query128
        assert abs(index.weights_scale - 1 / 64) < 1e-12
        w = index._output(index.weights_proj, x)
        if mode == "quant":
            index.apply_query_rope(q, cos, sin)
        q8, qs, weights = query128(q, w, cos, sin, rope=mode == "fused")
    return prepared_cls(query=q, weights=weights, quantized_query=q8, query_scale=qs)


def _install_sort(indexer):
    from .index_kernels910 import ordered
    old = indexer.prepare_indexer_indices

    def sort(selected, positions, compress_ratio, output=None, *, indices_output=None, lengths_output=None):
        target = output if indices_output is None else indices_output
        if (selected.shape == (6, 512) and selected.dtype == torch.int32 and selected.is_contiguous()
                and positions.shape == (6,) and positions.is_contiguous() and compress_ratio in (1, 2)
                and (output is None or indices_output is None)):
            return ordered(selected, positions, compress_ratio, target, lengths_output)
        return old(selected, positions, compress_ratio, output, indices_output=indices_output,
                   lengths_output=lengths_output)

    indexer.prepare_indexer_indices = sort


def install():
    from vllm.config import get_current_vllm_config
    from vllm_ascend.attention import dsa_v41 as dsa
    from vllm_ascend.models.deepseek_v41 import indexer

    cfg = get_current_vllm_config()
    cap = cfg.model_config.max_model_len
    pc = cfg.parallel_config
    if cfg.scheduler_config.max_num_seqs != 1 or pc.prefill_context_parallel_size != 1 or cap > 8192:
        raise ValueError("index910 supports BS1, no PCP, cap <= 8192")
    if cap <= 512:
        print("LX_INDEX disabled for cap<=512; use short910", flush=True)
        return
    cls = dsa.AscendDSAV41Impl
    if getattr(cls, "_lx_index_installed", False):
        return
    opts = Options.read(cap)
    if opts.sort or opts.c2_all or opts.prep in ("quant", "fused"):
        from .index_kernels910 import ordered
    if opts.sort:
        _install_sort(indexer)
    old_prep = cls._prepare_indexer_inputs
    old_cache = cls._prepare_compressed_cache
    old_select = cls._select_sparse_indices
    seen = set()

    def prep(self, attn, hidden_states, qr, cos, sin):
        if not (_eligible(self, attn) and hidden_states.shape == (6, 5120)):
            return old_prep(self, attn, hidden_states, qr, cos, sin)
        if opts.c2_all and self.role.compress_ratio == 2:
            return None
        if (opts.prep == "old" or hidden_states.dtype != torch.bfloat16 or not isinstance(qr, torch.Tensor)
                or qr.shape != (6, 1280) or qr.dtype != torch.bfloat16):
            return old_prep(self, attn, hidden_states, qr, cos, sin)
        index = attn.indexer
        args = (dsa.DeepseekV41PreparedIndexer, index, hidden_states, qr, cos, sin)
        # Existing aux stream is idle after the QKV write. Only source layers
        # have a compressor to overlap. Other layers use a single stream.
        if opts.parallel and self.role.is_kv_source:
            main = torch.npu.current_stream()
            aux = dsa.dsv4_dsa_overlap_stream()
            aux.wait_stream(main)
            with torch.npu.stream(aux):
                result = project(*args, opts.prep)
                result.quantize_done = aux.record_event()
            # The original _select_sparse_indices waits on this event before
            # consuming the quantized query. Capture owns graph-stable buffers.
            if not torch.npu.is_current_stream_capturing():
                for y in (result.query, result.quantized_query, result.weights, result.query_scale):
                    y.record_stream(main)
        else:
            result = project(*args, opts.prep)
        key = (self.role.compress_ratio, self.role.is_kv_source)
        if key not in seen and not torch.npu.is_current_stream_capturing():
            seen.add(key)
            print("LX_INDEX active", key, opts.prep, "aux", result.quantize_done is not None, flush=True)
            if opts.check:
                if result.quantize_done is not None:
                    torch.npu.current_stream().wait_event(result.quantize_done)
                ref = project(*args, "native")
                for name in ("quantized_query", "query_scale", "weights"):
                    a, b = getattr(result, name), getattr(ref, name)
                    print("LX_INDEX check", key, name, "diff", int((a != b).sum()), "/", a.numel(), flush=True)
        return result

    def cache(self, attn, hidden_states, cos, sin, local_metadata, global_metadata, prepared_indexer):
        # C2 fallback get_cos_and_sin_dsa may overwrite the query's shared
        # RoPE table. In that rare path finish the aux reader before fallback.
        if (self.role.is_kv_source and self.role.compress_ratio == 2 and prepared_indexer is not None
                and prepared_indexer.quantize_done is not None):
            st = local_metadata.compressor.state
            if st.c2_source_cos is None or st.c2_source_sin is None:
                torch.npu.current_stream().wait_event(prepared_indexer.quantize_done)
        return old_cache(self, attn, hidden_states, cos, sin, local_metadata, global_metadata, prepared_indexer)

    def select(self, attn, positions, metadata, *, prepared_indexer):
        if (opts.c2_all and prepared_indexer is None and positions.shape == (6,)
                and self.role.compress_ratio == 2 and _eligible(self, attn)):
            shared = attn.shared_state
            ids = shared.topk_indices[:6]
            lengths = shared.topk_lengths
            return ordered(None, positions.contiguous(), 2, ids, None if lengths is None else lengths[:6])
        return old_select(self, attn, positions, metadata, prepared_indexer=prepared_indexer)

    cls._prepare_indexer_inputs = prep
    cls._prepare_compressed_cache = cache
    if opts.c2_all:
        cls._select_sparse_indices = select
    cls._lx_index_installed = True
    print("LX_INDEX installed", cap, opts, flush=True)
