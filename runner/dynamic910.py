"""Length-aware target capture for one-request DSpark on 910.

Only omit query/ranking when the compressed prefix fits. The compressor, QLI
key store, SWA and all long KV writes continue even inside the shorter graphs.
Replay selects a pre-built graph using an existing CPU upper bound, and never
awaits a D2H copy of the true device position.
"""
from __future__ import annotations

import os
import torch

_record_limit=0


def choose(upper,variants=(512,1025)):
    if upper<6:return 0
    for length in variants:
        if upper<=length:return length
    return 0


def install():
    from vllm.config import get_current_vllm_config
    from vllm_ascend.attention.dsa_v41 import AscendDSAV41Impl as Impl
    from vllm_ascend.worker.v2.aclgraph_utils import ModelAclGraphManager as G
    from vllm_ascend.worker.v2.model_runner import NPUModelRunner as R
    from short910 import _visible
    cfg=get_current_vllm_config()
    pc=cfg.parallel_config
    assert cfg.scheduler_config.max_num_seqs==1 and pc.prefill_context_parallel_size==1
    assert pc.pipeline_parallel_size==pc.data_parallel_size==1
    assert cfg.model_config.max_model_len>512
    assert not cfg.cache_config.swa_bounded_replay
    assert cfg.speculative_config.num_speculative_tokens==5
    assert not getattr(G,'_lx_dynamic',False)
    variants=tuple(sorted(set(map(int,os.getenv('LX_GRAPH_LIMITS','512,1025').split(',')))))
    assert set(variants)<={512,1025}
    orig_capture=G.capture
    orig_run=G.run_fullgraph
    orig_prepare=R._prepare_inputs_impl
    old_prep=Impl._prepare_indexer_inputs
    old_sel=Impl._select_sparse_indices
    # Nonzero only in the target's extra warmup and capture, never on eager requests.
    capture_cap=0

    def applies(impl):
        role=impl.role
        return (capture_cap and role.has_long_context and
                impl.topology is not None and impl.topology.index_topk==512 and
                role.compress_ratio in (1,2) and capture_cap//role.compress_ratio<=512)

    def prep(self,attn,hidden_states,qr,cos,sin):
        if applies(self) and hidden_states.shape==(6,5120):return None
        return old_prep(self,attn,hidden_states,qr,cos,sin)

    def select(self,attn,positions,metadata,*,prepared_indexer):
        if not applies(self) or positions.shape!=(6,):
            return old_sel(self,attn,positions,metadata,prepared_indexer=prepared_indexer)
        shared=attn.shared_state
        ids=shared.topk_indices[:6]
        if self.role.layer_idx in (2,20):
            assert ids.ndim==2 and ids.size(-1)==512 and ids.stride(-1)==1 and positions.is_contiguous()
            lens=shared.topk_lengths
            assert lens is None or (lens.is_contiguous() and lens.numel()>=6)
            _visible[(6,)](positions,ids,ids if lens is None else lens,ids.stride(0),
                            self.role.compress_ratio,lens is not None)
        return ids

    def capture(self,*args,**kw):
        global _record_limit
        nonlocal capture_cap
        result=orig_capture(self,*args,**kw)
        if (getattr(self,'_max_full_descs_to_capture',None) is not None or
            not self.graphs or not any(d.num_tokens==6 for d in self.graphs)):return result
        assert len(self.graphs)==1
        original=self.graphs
        buffers=(self.hidden_states,tuple(self.aux_hidden_states))
        self._lx_length_graphs={}
        try:
            for limit in variants:
                _record_limit=capture_cap=limit
                self.graphs={}
                orig_capture(self,*args,**kw)
                assert original.keys()==self.graphs.keys()
                assert self.hidden_states is buffers[0]
                assert tuple(map(id,self.aux_hidden_states))==tuple(map(id,buffers[1]))
                self._lx_length_graphs[limit]=self.graphs
                print('LX_GRAPH captured',limit,len(self.graphs),flush=True)
        finally:
            self.graphs=original
            _record_limit=capture_cap=0
        return result

    def prepare(self,scheduler_output,batch_req_state,batch_desc):
        batch=orig_prepare(self,scheduler_output,batch_req_state,batch_desc)
        self._lx_upper=0
        if (batch_req_state.num_tokens==6 and len(batch_req_state.req_ids)==1 and
            len(scheduler_output.scheduled_spec_decode_tokens.get(batch_req_state.req_ids[0],()))==5):
            lens=batch.seq_lens_cpu_upper_bound
            if lens is not None and lens.device.type=='cpu' and lens.numel()==1:
                self._lx_upper=int(lens[0])
        return batch

    def run(self,desc):
        runner=self.model_runner
        upper=getattr(runner,'_lx_upper',0)
        runner._lx_upper=0
        limit=choose(upper,variants) if desc.num_tokens==6 else 0
        graphs=getattr(self,'_lx_length_graphs',{}).get(limit)
        if hasattr(runner,'_lx_rows') and runner._lx_rows:
            runner._lx_rows[-1].update(graph_limit=limit if graphs else 0,upper=upper)
        if not graphs:return orig_run(self,desc)
        normal=self.graphs
        try:
            self.graphs=graphs
            return orig_run(self,desc)
        finally:
            self.graphs=normal

    Impl._prepare_indexer_inputs=prep
    Impl._select_sparse_indices=select
    # Consult exactly the same policy when a paged attention kernel replaces
    # the sorted, fully visible prefix. No host read of device lengths.
    Impl._lx_visible_prefix=applies
    G.capture=capture
    G.run_fullgraph=run
    G._lx_dynamic=True
    R._prepare_inputs_impl=prepare
