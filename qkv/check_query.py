"""Exercise the installed DSv4.1 preprocess entry and queued op with one local shard.

No model files or network. Run after qkv/build.sh with runner and repository
root on PYTHONPATH. The mock objects provide tensors and omit the indexer.
"""
import json
import os
from types import SimpleNamespace as NS

import torch
import torch_npu as n
import qkv
import qkv910


@torch.inference_mode()
def validate(cls,t,stream,mode):
    assert mode in (6,7,9)
    torch.manual_seed(t+8462)
    os.environ['LX_QB_ROPE']=str(mode)
    def linear(k,d):
        w=torch.randint(-128,128,(k,d),dtype=torch.int8,device='npu')
        return NS(weight=n.npu_format_cast(w,29),
                  weight_scale=(torch.rand(d,device='npu')*.001+.0003).bfloat16(),bias=None)
    def norm(d):
        return NS(weight=torch.ones(d,dtype=torch.bfloat16,device='npu'),variance_epsilon=1.e-20)
    cache=torch.zeros((2,128,1,512),dtype=torch.bfloat16,device='npu')
    att=NS(wq_a=linear(5120,1280),wkv=linear(5120,512),wq_b=linear(1280,4096),
           q_norm=norm(1280),kv_norm=norm(512),dsa_attn=NS(swa_cache_layer=NS(kv_cache=cache)),
           v41_impl=NS(),head_dim=512,nope_head_dim=448,rotary_emb=NS(layername='probe'))
    assert qkv910.pack(att)
    phase=torch.randn((t,32),device='npu').repeat_interleave(2,dim=-1).view(t,1,1,64)
    cos,sin=phase.cos(),phase.sin()
    xy=torch.tensor([[(126+i)//128,(126+i)%128] for i in range(t)],device='npu',dtype=torch.int32)
    swa=NS(num_actual_tokens=t,slot_mapping=xy,global_metadata=None)
    md=NS(swa=swa,rope=lambda *args:(cos,sin))
    impl=NS(role=NS(is_index_source=False),multistream_dsv4_dsa_overlap=True,
            _prepare_indexer_inputs=lambda *args:None,_prepare_compressed_cache=lambda *args:None,
            _apply_rotary=cls._apply_rotary)
    impl._multistream_qkv=lambda *a,**kw:cls._multistream_qkv(impl,*a,**kw)
    hidden=torch.randn((t,5120),device='npu').bfloat16()
    def run():
        return cls._preprocess(impl,att,hidden,md,md)[0]
    def reference():
        x,s=n.npu_dynamic_quant(hidden)
        ab=n.npu_quant_matmul(x,*att._lx_pair,pertoken_scale=s,output_dtype=hidden.dtype)
        _,qi,qs=qkv.apply(att,ab,cos,sin,swa,4,False)
        b=att.wq_b
        y=n.npu_quant_matmul(qi,b.weight,b.weight_scale,pertoken_scale=qs,output_dtype=hidden.dtype)
        torch.ops._C_ascend.inplace_partial_rotary_mul(y.view(t,1,8,512),cos,sin,'interleave',[448,512])
        return y.view(t,8,512)
    ref=reference().cpu()
    assert torch.equal(run().cpu(),ref)
    # The marker must not affect fallback calls or a subsequent inverse rotation.
    stored=att._lx_query
    del att._lx_query
    assert torch.equal(run().cpu(),ref)
    att._lx_query=stored
    qkv910._qb_captured.clear()
    graph=torch.npu.NPUGraph()
    with torch.npu.graph(graph,stream=stream): out=run()
    assert not hasattr(out,'_lx_query_rope') and t in qkv910._qb_seen and t in qkv910._qb_captured
    for i in range(16):
        hidden.copy_(torch.randn((t,5120),device='npu').bfloat16())
        phase.copy_(torch.randn((t,32),device='npu').repeat_interleave(2,dim=-1).view(t,1,1,64))
        cos.copy_(phase.cos())
        sin.copy_(phase.sin())
        ref=reference()
        cache_ref=cache.cpu()
        cache.zero_()
        graph.replay()
        stream.synchronize()
        assert torch.equal(out.cpu(),ref.cpu()) and torch.equal(cache.cpu(),cache_ref),(mode,t,i)
        z=out.clone()
        cls._apply_rotary(att,z,cos,sin,inverse=True)
        torch.ops._C_ascend.inplace_partial_rotary_mul(ref.view(t,1,8,512),cos,-sin,'interleave',[448,512])
        assert torch.equal(z.cpu(),ref.cpu())
    print(json.dumps(dict(t=t,mode=mode,replays=16,query_values=16*t*4096,capture=True,errors=0)),flush=True)


if __name__=='__main__':
    assert os.environ.get('TASK_QUEUE_ENABLE')=='1' and __debug__
    os.environ.update(LX_QKV_SPLIT='asc',LX_QKV_MODE='4',LX_QB_ROPE='6')
    torch.npu.set_device(0)
    torch.npu.config.allow_internal_format=True
    from mhc import mhc910
    mhc910.initialize()
    qkv910.install()
    from vllm_ascend.attention.dsa_v41 import AscendDSAV41Impl
    s=torch.npu.Stream()
    s.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(s):
        for t in (6,5):
            for mode in (6,7,9):validate(AscendDSAV41Impl,t,s,mode)
