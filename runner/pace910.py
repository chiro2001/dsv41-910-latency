"""Order independent shared W8 and routed W4 streams in a short FFN.

Keep router, token permutation, quantization and accumulation identical. Use
a dependency on the final pack of the routed input to avoid a competing W8
projection being submitted just before a large sparse Cube launch on A3.
"""
import os
import torch
import torch_npu as n
from moe import a3_adapter as a3


def install():
    original=a3.run
    schedule=os.environ.get('LX_PACE','pack')
    assert schedule in ('pack','route','dispatch','gate','merge','early','both','serial','gemm')
    single=os.getenv('LX_PACE_TARGET','0')=='1'
    stream_mode=os.getenv('LX_STREAM_MM','0')
    if stream_mode!='0':
        from moe import a3_stream as stream_mm
        stream_mm.initialize()
        up_schedule,down_schedule=map(int,stream_mode.split(','))
    def project(x,info,weight,tile,first):
        w,sc,_=weight
        if stream_mode!='0':
            return stream_mm.gemm(x,info,w,sc,tile,up_schedule if first else down_schedule)
        return torch.ops.lx_a3_sparse.gemm(x,info,w,sc,tile)
    print('LX_PACE',schedule,'target only',single,'mm',stream_mode,flush=True)

    def run(m,x,stage="both"):
        if (m.stream is None or not m.fused_shared or not m.sparse or
                m.sparse[0]!='both' or (single and x.shape[0]!=6)):
            return original(m,x,stage)
        here=torch.npu.current_stream()
        other=m.stream
        other.wait_stream(here)
        with torch.npu.stream(other):
            x8,s=n.npu_dynamic_quant(x)
            u=n.npu_quant_matmul(x8,*m.s13,output_dtype=torch.int32)
        p,ids=m.route(x)
        if schedule=='route':other.wait_stream(here)
        direct=stage in ('dispatch','both') and m.direct
        if stage in ('dispatch','both'):
            q,idx,groups,scales=torch.ops.lx_a3_moe.dispatch(x,ids,0,m.e,direct)
        else:
            q,idx,groups,scales=n.npu_moe_init_routing_v2(
                x,ids,active_num=ids.numel(),expert_num=m.e,
                expert_tokens_num_type=1,expert_tokens_num_flag=True,
                active_expert_range=[0,m.e],quant_mode=1)
        if schedule=='dispatch':other.wait_stream(here)
        packed,info=(q,groups) if direct else torch.ops.lx_a3_sparse.pack(q,ids,idx)
        if schedule in ('pack','both'):other.wait_stream(here)
        _,up,down=m.sparse
        raw=project(packed,info,m.w13,up,True)
        if schedule=='gemm':other.wait_stream(here)
        with torch.npu.stream(other):
            a,ts=torch.ops._C_ascend.npu_dequant_swiglu_quant(
                x=u,weight_scale=m.s13_fp,activation_scale=s,
                activate_left=True,quant_mode=1,swiglu_mode=1,clamp_limit=10.)
        if schedule in ('gate','both'):other.wait_stream(here)
        mids,ms=torch.ops.lx_a3_sparse.merge(raw,info,m.w13[2],scales.view(-1),True)
        if schedule=='merge':other.wait_stream(here)
        if schedule=='serial':here.wait_stream(other)
        with torch.npu.stream(other):
            shared=n.npu_quant_matmul(a,*m.s2,pertoken_scale=ts,output_dtype=torch.bfloat16)
        result=project(mids,info,m.w2,down,False)
        z=torch.ops.lx_a3_sparse.merge(result,info,m.w2[2],ms.view(-1),False)[0]
        if stage in ('combine','both'):
            here.wait_stream(other)
            return torch.ops.lx_a3_moe.combine(z,idx,p,shared)
        routed=n.npu_moe_token_unpermute(z,idx.abs(),probs=p.bfloat16())
        here.wait_stream(other)
        return m.runner._maybe_fused_muls_add(shared,routed) if hasattr(m,'runner') else routed+shared

    a3.run=run
