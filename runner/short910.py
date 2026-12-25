"""Exact sorted visible TopK for a deployment capped at index_topk tokens.

No launch may transition to >512 in this mode. C1/C2 cache writes, context
projection and per-token causal bounds remain unchanged. Prefill uses native
QLI.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _visible(p,indices,lengths,STRIDE:tl.constexpr,RATIO:tl.constexpr,HAS_LEN:tl.constexpr):
    i=tl.program_id(0)
    j=tl.arange(0,512)
    q=tl.load(p+i)
    top=(q+1)//RATIO
    tl.store(indices+i*STRIDE+j,tl.where(j<top,j,-1))
    if HAS_LEN:
        tl.store(lengths+i,tl.minimum(512,top))


def install():
    from vllm.config import get_current_vllm_config
    from vllm_ascend.attention.dsa_v41 import AscendDSAV41Impl as Impl
    cfg=get_current_vllm_config()
    limit=cfg.model_config.max_model_len
    assert limit<=512 and cfg.scheduler_config.max_num_seqs==1, 'short910 requires a maximum sequence length of 512 and BS=1'
    old_prep=Impl._prepare_indexer_inputs
    old_sel=Impl._select_sparse_indices
    def prep(self,attn,hidden_states,qr,cos,sin):
        if hidden_states.shape[0]==6 and self.topology is not None and self.topology.index_topk==512:
            return None
        return old_prep(self,attn,hidden_states,qr,cos,sin)
    def select(self,attn,positions,metadata,*,prepared_indexer):
        if positions.numel()!=6 or not self.role.has_long_context or self.topology.index_topk!=512:
            return old_sel(self,attn,positions,metadata,prepared_indexer=prepared_indexer)
        shared=attn.shared_state
        ids=shared.topk_indices[:6]
        # Layers 2..19 share causal coverage, as do layers 20..39.
        if self.role.layer_idx in (2,20):
            assert ids.ndim==2 and ids.size(-1)==512 and ids.stride(-1)==1
            lens=shared.topk_lengths
            if lens is not None:
                assert lens.is_contiguous() and lens.numel()>=6
            assert positions.is_contiguous()
            _visible[(6,)](positions,ids,ids if lens is None else lens,ids.stride(0),
                            self.role.compress_ratio,lens is not None)
        return ids
    Impl._prepare_indexer_inputs=prep
    Impl._select_sparse_indices=select
    print('LX_SHORT length cap',limit,'sorted indices from causal coverage',flush=True)
