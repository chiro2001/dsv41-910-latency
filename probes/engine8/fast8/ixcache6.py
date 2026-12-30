"""Write the four index-source KV pairs in one vector launch per layer."""
import torch,os,torch_npu as n,qkv
from math import gcd
from pathlib import Path
def install(Impl,project):
    from vllm_ascend.device.device_op import DeviceOperator
    torch.ops.load_library(str(Path(__file__).parent/'ixcache/entry.so'))
    orig=Impl._write_compressed_caches
    audit=os.environ['DSV41_FAST8']=='check'
    if audit:assert project is not None and project.audit
    mode=int(audit)
    def publish(self,attn,latent,c,s,md,dense_indexer=None):
        if not torch.npu.is_current_stream_capturing() or latent.shape!=(6,512) or dense_indexer is not None:
            return orig(self,attn,latent,c,s,md,dense_indexer)
        idx=attn.indexer
        assert self.role.layer_idx in (2,8,14,20) and self.role.is_kv_source and self.role.is_index_source
        assert idx.owns_k and idx.width==128 and idx.rope_width==64 and idx.k_norm.variance_epsilon==1.e-20
        assert idx.packed_cache_ops is None and getattr(attn,"packed_cache_ops",None) is None
        c=c[:6];s=s[:6]
        ki=md.indexer.cache.slot_mapping[:6]
        li=md.compressor.cache.slot_mapping[:6]
        k_cache,scale_cache=idx.k_cache.kv_cache
        cache=attn.long_kv_cache.kv_cache
        x=idx.wk(latent)
        nm,rt,qi,qs,lv=torch.ops.lx_cache6.publish(x,idx.k_norm.weight,latent,c,s,qkv._lut,ki,li,k_cache,scale_cache,cache,mode)
        if audit:
            ref=idx.k_norm(x)
            project.diff('key_norm',nm,ref)
            moved=ref.clone()
            DeviceOperator.apply_partial_rotary_inplace(moved.view(6,1,128),c,s,start=64,end=128)
            project.diff('key_rope',rt,moved)
            ii,ff=n.npu_dynamic_quant(moved,dst_type=torch.int8)
            ff=ff.view(6,1).half()
            project.diff('key_quant',qi,ii);project.diff('key_scale',qs,ff)
            l=latent.clone()
            self._apply_rotary(attn,l.view(6,1,512),c,s)
            project.diff('long_rope',lv,l)
            def saved(name,src,xy,want):
                p=xy[:,0].long();j=xy[:,1].long()
                mask=((p>=0)&(p<src.size(0))&(j>=0)&(j<src.size(1))).view(6,1)
                # Advanced indexing on padded pages can materialize a full contiguous cache.
                # Select only the six written rows, retaining the physical page pitch.
                width=src.stride(1)
                stripe=gcd(src.stride(0),width)
                pitch=src.stride(0)//stripe
                parts=width//stripe
                assert pitch>=src.size(1)*parts and width==want.numel()//6
                rows=(src.size(0)-1)*pitch+src.size(1)*parts
                flat=src.as_strided((rows,stripe),(stripe,1))
                offsets=p.clamp(0,src.size(0)-1)*pitch+j.clamp(0,src.size(1)-1)*parts
                if parts>1:
                    offsets=(offsets[:,None]+torch.arange(parts,device=src.device)).reshape(-1)
                got=flat.index_select(0,offsets).view_as(want)
                project.diff(name,got,torch.where(mask,want,got))
            saved('key_saved',k_cache,ki,ii)
            saved('scale_saved',scale_cache,ki,ff)
            saved('long_saved',cache,li,l)
            project.checks['published'].add_(1)
    Impl._write_compressed_caches=publish
