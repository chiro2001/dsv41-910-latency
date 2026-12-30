"""Overlap T6 index projection and compressed KV production on 910C."""
from collections import Counter
import torch

def install():
    from vllm_ascend.attention.dsa_v41 import AscendDSAV41Impl as Impl, DeepseekV41PreparedIndexer, dsv4_dsa_overlap_stream
    from vllm.config import get_current_vllm_config
    import dynamic910
    from . import ixc2pair, ixcache6, ixpool6
    from .ixproject import IxProject
    import torch_npu as npu
    cfg=get_current_vllm_config()
    assert __debug__ and cfg.load_config.load_format=='dummy'
    assert torch.distributed.get_world_size()==8 and cfg.scheduler_config.max_num_seqs==1
    assert cfg.model_config.max_model_len==8192 and hasattr(Impl,'_lx_visible_prefix')
    assert torch.npu.get_device_name(torch.npu.current_device())=='Ascend910_9382'
    project=IxProject()
    project.install()
    ixpool6.install(project)
    ixc2pair.install(Impl,project)
    ixcache6.install(Impl,project)
    orig=Impl._prepare_inputs_and_caches
    caps=Counter()
    def inputs(self,attn,x,meta,by_prefix):
        if (not self.role.is_index_source or not torch.npu.is_current_stream_capturing() or
            x.shape!=(6,5120) or meta.swa.num_actual_tokens!=6 or meta.swa.global_metadata is not None):
            return orig(self,attn,x,meta,by_prefix)
        have_kv=self.role.is_kv_source
        rank=not self._lx_visible_prefix()
        if not rank and not have_kv:return orig(self,attn,x,meta,by_prefix)
        assert self.multistream_dsv4_dsa_overlap and attn.indexer.fused_prologue_qw is None
        assert getattr(attn,"packed_cache_ops",None) is None and meta.swa.num_reqs==1
        assert attn.indexer.n_heads==32 and attn.indexer.width==128 and attn.indexer.rope_width==64
        assert self.role.layer_idx in (2,8,14,20,24,28,32,36)
        cos,sin=meta.rope(attn.rotary_emb.layername,6)
        main=torch.npu.current_stream()
        aux=dsv4_dsa_overlap_stream()
        assert main != aux
        aux.wait_stream(main)
        # KV producers already own the auxiliary stream. On the other layers
        # the same stream can take the quantized Q as soon as it is available.
        late=have_kv and rank
        eager=not have_kv and rank
        if rank:
            mod=attn.indexer
            w=mod.weights_proj.weight
            assert mod.weights_proj.bias is None and abs(mod.weights_scale-1./64)<1.e-12
            assert w.shape==(32,5120) and w.is_contiguous() and npu.get_npu_format(w) in (0,2)
        if have_kv:
            with torch.npu.stream(aux):
                self._compress_and_write_caches(attn,x,cos,sin,meta,meta)
        if eager:
            assert project.early is None
            project.early=(attn,aux,main,(x,w))
        try:
            q,qr,done=self._multistream_qkv(attn,x,cos,sin,meta.swa)
            if eager:assert project.early is None and hasattr(qr,'_ix6_ready')
        finally:
            if eager:project.early=None
        assert done is None
        self._apply_rotary(attn,q,cos,sin)
        p=None
        if rank:
            assert not self.use_deepselect_indexer
            if eager:
                query,qi,qs=qr._ix6_ready
            elif late:
                query,qi,qs=project(mod,qr,cos,sin,joint=(x,w))
            else:
                raise AssertionError('unexpected routing')
            raw,weights=qi._ix_head_pair
            p=DeepseekV41PreparedIndexer(query,weights,qi,qs)
        main.wait_stream(aux)
        if rank and project.audit:
            project.diff('head_raw',raw,mod._output(mod.weights_proj,x))
            project.checks['head_calls'].add_(1)
            project.diff('weights',weights,attn.indexer.project_weights(x).to(torch.float16))
        key=(dynamic910._record_limit,self.role.layer_idx,rank,have_kv)
        caps[key]+=1
        return q.to(x.dtype),p
    Impl._prepare_inputs_and_caches=inputs
    import trace910
    orig_fetch=trace910.fetch
    def fetch(*a,**kw):
        out=orig_fetch(*a,**kw)
        totals=Counter(k[1] for k in caps for _ in range(caps[k]))
        assert set(totals)=={2,8,14,20,24,28,32,36} and all(totals[k]==(3 if k<24 else 2) for k in totals),dict(totals)
        expected={(cap,j,cap==0 or (cap==1025 and j>=20),j<=20)
                  for cap in (0,512,1025) for j in (2,8,14,20,24,28,32,36)
                  if j<=20 or cap!=512}
        assert set(caps)==expected and all(v==1 for v in caps.values()),caps
        checks={k:int(v.item()) for k,v in project.checks.items()}
        assert not any(v for k,v in checks.items() if k!='published' and not k.endswith('calls')),checks
        out['hooks']['pipeline']=dict(audit=checks,captures={str(k):v for k,v in totals.items()})
        return out
    trace910.fetch=fetch
