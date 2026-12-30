"""Keep the ring-state update intact and issue the two FP32 projections together."""
from pathlib import Path
import os,torch,torch_npu as npu

def install(Impl,project):
    import vllm_ascend.attention.dsa_v41 as dsa
    torch.ops.load_library(str(Path(__file__).parent/'ixc2/entry.so'))
    audit=os.environ['DSV41_FAST8']=='check'
    if audit:assert project is not None and project.audit
    assert not npu.npu.matmul.allow_hf32
    old=Impl._compress_and_write_caches
    def compress(self,attn,hidden_states,cos,sin,local_metadata,global_metadata,*,prepared_indexer=None):
        if (self.role.compress_ratio!=2 or hidden_states.shape!=(6,5120) or prepared_indexer is not None or
            not torch.npu.is_current_stream_capturing()):
            return old(self,attn,hidden_states,cos,sin,local_metadata,global_metadata,prepared_indexer=prepared_indexer)
        assert self.role.layer_idx in (2,8,14)
        c=attn.compressor
        state=local_metadata.compressor.state
        if state.c2_metadata_group_id is not None:
            dsa.wait_for_device_metadata(dsa.DeviceMetadataStage.COMPRESSOR,state.c2_metadata_group_id)
        x=getattr(hidden_states,'_ix6_c2_x',None)
        if x is None:x=hidden_states.float()
        self._quantize_indexer_query(attn,prepared_indexer,local_metadata)
        w=c.wkv.weight
        g=c.wgate.weight
        wp=attn.indexer.weights_proj.weight
        assert c.wkv.bias is None and c.wgate.bias is None
        assert all(npu.get_npu_format(v) in (0,2) and v.is_contiguous() and v.dtype==torch.float32 for v in (x,w,g))
        kv,score=torch.ops.lx_c2.pair(x,w,g,0)
        if audit:
            project.diff('c2_wkv',kv,c.wkv(x))
            project.diff('c2_gate',score,c.wgate(x))
            project.checks['c2_calls'].add_(1)
        latent=c.pool_projected(kv,score,state,prev_rows=None,prev_row_indices=None)
        co=state.c2_source_cos
        sn=state.c2_source_sin
        if co is None or sn is None:
            fallback_cos,fallback_sin=dsa.get_cos_and_sin_dsa(state.c2_source_positions)
            co=fallback_cos[attn.rotary_emb.layername]
            sn=fallback_sin[attn.rotary_emb.layername]
        self._write_compressed_caches(attn,latent,co,sn,global_metadata)
    Impl._compress_and_write_caches=compress
