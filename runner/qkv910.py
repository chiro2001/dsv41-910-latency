"""Batch-one W8A8 projection packing for the Ascend 910 DSv4.1 layer.
Precompute once after weight loading, before capture. Models are immutable.
"""
import os
import torch
import torch_npu as n


@torch.inference_mode()
def pack(a):
    if not all(hasattr(a,k) for k in ('wq_a','wq_b','wkv','q_norm','kv_norm','dsa_attn','v41_impl')):return False
    qa,kv,qb=a.wq_a,a.wkv,a.wq_b
    if any(getattr(x,'bias',None) is not None or x.weight.dtype!=torch.int8 or
           not hasattr(x,'weight_scale') or x.weight_scale.dtype!=torch.bfloat16 for x in (qa,kv,qb)):
        return False
    if qa.weight.shape!=(5120,1280) or kv.weight.shape!=(5120,512) or qb.weight.shape[0]!=1280:return False
    if getattr(a,'packed_cache_ops',None) is not None:return False
    def nd(x):
        return n.npu_format_cast(x,2) if n.get_npu_format(x)!=2 else x
    merged=torch.cat((nd(qa.weight),nd(kv.weight)),dim=1)
    scales=torch.cat((qa.weight_scale,kv.weight_scale))
    for key,w in [('qa',merged),('qb',qb.weight)]:
        spec=os.getenv('LX_W8_'+key.upper())
        if spec:
            from w8 import Tile
            tile=Tile.parse(spec)
            setattr(a,'_lx_'+key,(tile,tile.pack(w)))
    mode=os.getenv('LX_QB_ROPE')
    if (mode is not None and qb.weight.shape==(1280,4096) and qb.weight_scale.numel()==4096
        and a.head_dim==512 and a.nope_head_dim==448 and not hasattr(a,'_lx_qb')):
        import qkv
        mode=int(mode)
        if mode not in (6,7,9):raise ValueError('Use Q_B mode 6, 7 or 9 for the 2-stripe layout')
        a._lx_query=(mode,qkv.pack_query((qb.weight,qb.weight_scale.reshape(-1).contiguous()),2))
    a._lx_pair=(None if hasattr(a,'_lx_qa') else n.npu_format_cast(merged,29),scales)
    return True


_boundary_qa=None
_lx_seen=set()
_qb_seen=set()
_qb_captured=set()


def install_rotary(cls):
    # vLLM-Ascend 0.35 calls this static method once on the exact Q tensor
    # returned by _multistream_qkv. Consume a per-output marker, never
    # suppress rotation on a KV, inverse or unrelated tensor.
    original=cls._apply_rotary
    def rotate(attn,value,cos,sin,*,inverse=False):
        marker=getattr(value,'_lx_query_rope',None)
        if marker is None:
            return original(attn,value,cos,sin,inverse=inverse)
        if inverse or marker[0] is not attn or marker[1] is not cos or marker[2] is not sin:
            raise RuntimeError('Unexpected rotary call after fused Q_B')
        del value._lx_query_rope
        _qb_seen.add(value.shape[0])
        if torch.npu.is_current_stream_capturing():_qb_captured.add(value.shape[0])
        return value
    cls._apply_rotary=staticmethod(rotate)


def install():
    from vllm_ascend.worker.v2.model_runner import NPUModelRunner
    from vllm_ascend.attention import dsa_v41 as a
    model_loader=NPUModelRunner.load_model
    @torch.inference_mode()
    def load(self,*args,**kwargs):
        y=model_loader(self,*args,**kwargs)
        counts=[]
        for model in (self.model,getattr(self.speculator,'model',None)):
            if model is None:continue
            counts.append(sum(pack(m) for m in model.modules()))
            if os.getenv('LX_WO8')=='1':
                import wo910
                wo910.bind_model(model)
        print('LX_QKV packed',counts,flush=True)
        return y
    NPUModelRunner.load_model=load
    old=a.AscendDSAV41Impl._multistream_qkv
    if os.getenv('LX_QB_ROPE') is not None:
        if os.getenv('LX_QKV_SPLIT')!='asc':raise ValueError('Q_B fusion requires the Ascend C split')
        install_rotary(a.AscendDSAV41Impl)
    do_check=os.getenv('LX_QKV_CHECK','0')=='1'
    split=os.getenv('LX_QKV_SPLIT','0')
    if split=='asc':
        import qkv as aq
        aq.initialize()
        mode=int(os.getenv('LX_QKV_MODE','4'))
    elif split!='0':import split910
    fuse_rms=os.getenv('LX_QKV_DQ','0')=='1'
    seen=set()
    quant_seen=set()

    def qkv(self,attn,hidden_states,cos,sin,swa_metadata,*,start_swa_cache_write=None):
        pair=getattr(attn,'_lx_pair',None)
        if (pair is None or hidden_states.size(0) not in (5,6) or hidden_states.dtype!=torch.bfloat16 or
            start_swa_cache_write is not None or swa_metadata.global_metadata is not None):
            return old(self,attn,hidden_states,cos,sin,swa_metadata,start_swa_cache_write=start_swa_cache_write)
        _lx_seen.add(hidden_states.shape[0])
        main=torch.npu.current_stream()
        stream=a.dsv4_dsa_overlap_stream()
        ab=_boundary_qa(attn,hidden_states,'qa') if _boundary_qa is not None else None
        if ab is None:
            prepared=getattr(hidden_states,'_lx_mhc_quant',None)
            x,s=n.npu_dynamic_quant(hidden_states) if prepared is None else prepared
            qkey=(hidden_states.shape[0],prepared is not None,torch.npu.is_current_stream_capturing())
            if qkey not in quant_seen:
                quant_seen.add(qkey)
                print('LX_QKV mhc quant (tokens, prepared, capture)',qkey,flush=True)
            if prepared is not None:
                assert x.shape==hidden_states.shape and s.numel()==x.shape[0] and x.dtype==torch.int8 and s.dtype==torch.float32
            if hasattr(attn,'_lx_qa'):
                tile,w=attn._lx_qa
                ab=tile.launch(x,w,pair[1],s)
            else:
                ab=n.npu_quant_matmul(x,*pair,pertoken_scale=s,output_dtype=hidden_states.dtype)
        qa,kv=ab.split((1280,512),-1)
        idx=self.role.is_index_source
        packed_idx=idx and attn.indexer.fused_prologue_qw is not None
        if split=='asc':
            qr,qi,qs=aq.apply(attn,ab,cos,sin,swa_metadata,mode,idx and not packed_idx)
        elif split!='0':
            qr,qi,qs=split910.apply(attn,ab,cos,sin,swa_metadata,split=='quant' and (not idx or packed_idx))
        else:
            # Queue the small cache write as soon as both projections are available.
            stream.wait_stream(main)
            with torch.npu.stream(stream):
                kv=attn.kv_norm(kv.contiguous()).view(-1,1,512)
                self._apply_rotary(attn,kv,cos,sin)
                self._write_swa_cache(attn,swa_metadata,kv.squeeze(1))
            if fuse_rms and (not idx or packed_idx):
                qi,qs=torch.ops._C_ascend.npu_rms_norm_dynamic_quant(
                    qa.contiguous(),attn.q_norm.weight,epsilon=attn.q_norm.variance_epsilon)
                qr=None
            else:
                qr=attn.q_norm(qa.contiguous())
                qi,qs=n.npu_dynamic_quant(qr)
        fused=getattr(attn,'_lx_query',None)
        if fused is not None:
            qb_mode,packed=fused
            q=aq.query_rope(qi,qs,packed,cos,sin,qb_mode)
            q._lx_query_rope=(attn,cos,sin)
        elif hasattr(attn,'_lx_qb'):
            tile,w=attn._lx_qb
            q=tile.launch(qi,w,attn.wq_b.weight_scale,qs)
        else:
            q=n.npu_quant_matmul(qi,attn.wq_b.weight,attn.wq_b.weight_scale,
                                pertoken_scale=qs,output_dtype=hidden_states.dtype)
        if fused is None:q=q.unflatten(-1,(-1,512))
        if packed_idx:qr=(qi,qs)
        if split=="0":main.wait_stream(stream)
        shape=hidden_states.size(0),idx
        if shape not in seen and not torch.npu.is_current_stream_capturing():
            seen.add(shape)
            print('LX_QKV active',shape,'dq',fuse_rms,flush=True)
            if do_check:
                if split!='0':
                    xy=swa_metadata.slot_mapping[:ab.size(0)].long()
                    cache=attn.dsa_attn.swa_cache_layer.kv_cache
                    kv=cache[xy[:,0],xy[:,1]]
                q0,qr0,_=old(self,attn,hidden_states,cos,sin,swa_metadata)
                if fused is not None:self._apply_rotary(attn,q0,cos,sin)
                kv0=self._project_kv(attn,hidden_states,cos,sin)
                for key,x1,x0 in (('q',q,q0),('kv',kv.squeeze(1),kv0)):
                    diff=(x1-x0).float().norm()/x0.float().norm().clamp(min=1e-20)
                    print('LX_QKV check',key,shape,float(diff),float((x1!=x0).float().mean()),flush=True)
        return q,qr,None
    a.AscendDSAV41Impl._multistream_qkv=qkv
