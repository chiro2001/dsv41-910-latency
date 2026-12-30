"""T6 C2 token-aligned pooling with a single writer for the live ring state."""
from pathlib import Path
import os,torch,torch_npu as npu

def install(project):
    from vllm_ascend.models.deepseek_v41.compressor import DeepseekV41Compressor as C
    from vllm_ascend.ops.triton.compressor.compressor_triton import compressor_from_projected,STATE_RING_ROWS
    assert STATE_RING_ROWS==32
    torch.ops.load_library(str(Path(__file__).parent/'ixpool/entry.so'))
    audit=os.environ['DSV41_FAST8']=='check'
    if audit:assert project is not None and project.audit
    base=C.forward
    original=C.pool_projected
    def check_norm(c,h,latent,inv):
        expected=c.norm(h)
        _,ri=npu.npu_rms_norm(h,c.norm.weight,epsilon=1.e-20)
        project.diff('norm512',latent,expected)
        project.diff('pool_inv',inv[:,:1],ri.view(6,1))
        project.checks['norm_calls'].add_(1)
    def one(c,x):
        if not torch.npu.is_current_stream_capturing() or x.shape!=(6,5120) or c.ratio!=1:
            return base(c,x)
        v=c.wkv(x)
        assert c.norm.variance_epsilon==1.e-20 and npu.get_npu_format(v) in (0,2)
        _,latent,inv=torch.ops.lx_ixpool.run(v,c.norm.weight,None,None,None,audit)
        if audit:check_norm(c,v,latent,inv)
        return latent
    def two(c,kv,scores,metadata,*,prev_rows,prev_row_indices,normalize=True):
        if not (normalize and torch.npu.is_current_stream_capturing() and kv.shape==(6,512) and
                c.ratio==2 and prev_rows is None and prev_row_indices is None):
            return original(c,kv,scores,metadata,prev_rows=prev_rows,prev_row_indices=prev_row_indices,normalize=normalize)
        state=c.state_cache.kv_cache.squeeze(-2)
        md=metadata.c2_ring_metadata
        assert md.shape==(5,1) and metadata.max_query_len>=6 and c.norm.variance_epsilon==1.e-20
        assert all(t.is_contiguous() and npu.get_npu_format(t) in (0,2) for t in (kv,scores,state,md,c.norm.weight))
        if audit:
            # Shadow only the selected page. The original ring has one request and no PCP writes.
            page=md[4].long().clamp(0,state.size(0)-1)
            sample=state.index_select(0,page)
            shadow=torch.cat((sample,sample),dim=0)
            m=md.clone()
            m[4].copy_(((md[4]>0)&(md[4]<state.size(0))).to(torch.int32))
            out=kv.new_empty(kv.shape,dtype=torch.bfloat16)
            ref=compressor_from_projected(kv,scores,shadow,m,out,max_query_len=6,num_cores=c._ring_num_cores,
                                          prev_rows=None,prev_row_indices=None)
        pooled,latent,inv=torch.ops.lx_ixpool.run(kv,c.norm.weight,scores,state,md,audit)
        if audit:
            project.diff('pool_value',pooled,ref)
            project.diff('pool_state',state.index_select(0,page),shadow[1:2])
            check_norm(c,ref,latent,inv)
            project.checks['pool_calls'].add_(1)
        return latent
    C.forward=one
    C.pool_projected=two
