"""Single-request BF16 paged SWA in the T6 verification and T5 draft graphs."""
import os
from pathlib import Path
import torch

_seen={6:set(),5:set()}
_compressed={1:set(),2:set()}
_checked=0
_sparse={1:set(),2:set()}
_sparse_checked=0
_rotated=set()
_inverse_table=None
_shared=set()
_fresh=set()
_fallback={}
_native_seen={}


def _family(t,ratio):
    return f'c{ratio}' if ratio else f't{t}'


def _key(x):
    return (x.data_ptr(),tuple(x.size()),tuple(x.stride()),x.dtype,x.device)


def _group(ctx,role,state,q,cache,sink,seq,table,src,pages,ratio,ids,lengths,trig):
    # The v0.35 source layers overwrite the same top-k rows. Break the
    # chain at every writer, on graph and stream changes and on skipped layers.
    key=(role.kv_source_layer,role.index_source_layer,id(state),ratio,table.size(1),
         torch.npu.current_stream().npu_stream,*map(_key,(seq,src,pages,ids,lengths)))
    last=getattr(ctx,'_lx_selected_keys',None)
    previous=None
    layer=role.layer_idx
    if (not role.is_kv_source and not role.is_index_source and last is not None
            and last[0]+1==layer and last[1]==key):
        previous=last[2]
    out,created=torch.ops.lxr_paged.group(q,cache,sink,seq,table,src,pages,ratio,ids,lengths,*trig,
                                         previous=previous)
    if previous is None:
        if created is None:raise RuntimeError('Missing sparse key tile')
        previous=created
        _fresh.add(layer)
    else:
        _shared.add(layer)
    # Retain all inputs underlying the key while a consumer may use the tile.
    ctx._lx_selected_keys=(layer,key,previous,state,seq,src,pages,ids,lengths)
    if layer==39:
        print('LX_REUSE',sorted(_fresh),sorted(_shared),flush=True)
        del ctx._lx_selected_keys
    return out


def coverage():
    stats={f't{k}':len(v) for k,v in _seen.items()}
    if any(_compressed.values()):stats.update({f'c{k}':len(v) for k,v in _compressed.items()})
    if _checked:stats['checked']=_checked
    if _sparse_checked:
        stats.update(sparse_c1=len(_sparse[1]),sparse_c2=len(_sparse[2]),sparse_checked=_sparse_checked)
    if _rotated:stats.update(inverse=len(_rotated))
    if _fallback:
        stats.update(native={k:len(_native_seen[k]) for k in _fallback},
                     rejected=dict(_fallback),checked=_checked,
                     c1=len(_compressed[1]),c2=len(_compressed[2]))
        if os.getenv('LX_PAGED_INVERSE')=='1':stats['inverse']=len(_rotated)
        if os.getenv('LX_PAGED_SPARSE')=='1':
            stats.update(sparse_c1=len(_sparse[1]),sparse_c2=len(_sparse[2]),sparse_checked=_sparse_checked)
        if os.getenv('LX_REUSE')=='1':stats.update(gathers=len(_fresh),reused=len(_shared))
    if _fresh or _shared:
        enabled={i for i in range(2,40) if ('c2' if i<20 else 'c1') not in _fallback}
        if _fresh!=({2,8,14,20,24,28,32,36}&enabled) or _shared!=enabled-_fresh:
            raise RuntimeError('Unexpected V4.1 KV or top-k sharing boundaries')
        stats.update(gathers=len(_fresh),reused=len(_shared))
    return stats


def validate_sinks(use_sparse,rotate):
    from vllm_ascend.models.deepseek_v41.model import DeepseekV41DecoderLayer as Layer
    from vllm_ascend.worker.v2.model_runner import NPUModelRunner as Runner
    from paged_reference import AttentionMismatch, case, inverse_lut
    load=Runner.load_model
    @torch.inference_mode()
    def loaded(self,*args,**kwargs):
        global _checked,_sparse_checked,_inverse_table
        result=load(self,*args,**kwargs)
        groups={(6,0):[],(5,0):[],(6,1):[],(6,2):[]}
        for model,t in ((self.model,6),(self.speculator.model,5)):
            for m in model.modules():
                if isinstance(m,Layer):
                    attn=m.self_attn
                    role=getattr(attn,'role',None)
                    ratio=role.compress_ratio if role and role.has_long_context else 0
                    groups[t,ratio].append(attn.attn_sink)
        if [len(v) for v in groups.values()]!=[2,3,20,18]:
            raise ValueError('Unexpected paged layer counts')
        if rotate:_inverse_table=inverse_lut(groups[6,0][0].device)
        if _fallback or _checked:
            raise RuntimeError('Paged attention was already configured for this worker')
        for (t,r),sinks in groups.items():
            dev=sinks[0].device
            if not all(b.dtype==torch.float32 and b.shape==(8,) and b.device==dev
                       and b.is_contiguous() and torch.isfinite(b).all().item() for b in sinks):
                raise ValueError(('Invalid loaded attention sinks',t,r))
            # Disable the entire family before any graph capture. A compressed
            # family owns both prefix and sparse graphs, including key reuse.
            # Never count successful partial checks from a rejected family.
            try:
                args=dict(ratio=r,sinks=sinks,rotate=rotate)
                dense=case(t,dev,torch.npu.current_stream(),**args)
                sparse=case(t,dev,torch.npu.current_stream(),**args,sparse=True,
                            reuse=os.getenv('LX_REUSE')=='1') if use_sparse and r else 0
            except AttentionMismatch as exc:
                name=_family(t,r)
                _fallback[name]=exc.detail
                _native_seen[name]=set()
                print('LX_PAGED native fallback',name,exc.detail,flush=True)
                continue
            _checked+=dense
            _sparse_checked+=sparse
        if use_sparse:
            print('LX_SPARSE checked',_sparse_checked,'BF16 outputs using loaded sinks',flush=True)
        print('LX_PAGED checked',_checked,'BF16 outputs using loaded attention sinks',flush=True)
        return result
    Runner.load_model=loaded


def install():
    from vllm.config import get_current_vllm_config
    from vllm.forward_context import get_forward_context
    from vllm_ascend.attention.dsa_v41 import AscendDSAV41Impl as Impl, wait_for_device_metadata, DeviceMetadataStage
    cfg=get_current_vllm_config()
    pc=cfg.parallel_config
    if (cfg.scheduler_config.max_num_seqs!=1 or pc.prefill_context_parallel_size!=1
        or pc.decode_context_parallel_size!=1 or cfg.speculative_config.num_speculative_tokens!=5
        or cfg.cache_config.swa_bounded_replay):
        raise ValueError('Expected BS1, unsharded, non-rebased T6/T5 SWA')
    torch.ops.load_library(str(Path(__file__).resolve().parents[1]/'qkv/build/paged.so'))
    orig=Impl._forward_attention
    use_prefix=os.getenv('LX_PAGED_PREFIX')=='1'
    if use_prefix and not hasattr(Impl,'_lx_visible_prefix'):
        raise ValueError('Paged prefixes require length-specialized graphs')
    use_sparse=os.getenv('LX_PAGED_SPARSE')=='1'
    if use_sparse and not use_prefix:
        raise ValueError('Sparse attention requires the paged prefix path')
    rotate=os.getenv('LX_PAGED_INVERSE')=='1'
    reuse=os.getenv('LX_REUSE')=='1'
    if reuse and not (rotate and use_sparse):
        raise ValueError('Selected key reuse needs sparse attention and fused inverse rotation')
    if rotate and not use_sparse:
        raise ValueError('Fused inverse RoPE expects sparse attention')
    if use_prefix:
        validate_sinks(use_sparse,rotate)
    if rotate:
        previous=Impl._apply_rotary
        def consume(attn,value,cos,sin,*,inverse=False):
            marker=getattr(value,'_lx_attn_inverse',None)
            if marker is None:
                return previous(attn,value,cos,sin,inverse=inverse)
            if (not inverse or marker[0] is not attn or marker[1]!=cos.data_ptr() or marker[2]!=sin.data_ptr()
                or marker[3]!=cos.stride() or marker[4]!=sin.stride()):
                raise RuntimeError('Unexpected rotary call after fused attention')
            del value._lx_attn_inverse
            _rotated.add(id(attn))
            return value
        Impl._apply_rotary=staticmethod(consume)

    def run(self,attn,q,metadata,compressed_indices,*,source_cache=None):
        if not torch.npu.is_current_stream_capturing() or q.shape[0] not in (5,6):
            return orig(self,attn,q,metadata,compressed_indices,source_cache=source_cache)
        t=q.size(0)
        ratio=self.role.compress_ratio if self.role.has_long_context else 0
        family=_family(t,ratio)
        if family in _fallback:
            # Return the original tensor without the inverse-RoPE marker.
            # The normal vLLM caller then performs the inverse rotation once.
            if reuse and ratio:
                ctx=get_forward_context()
                if hasattr(ctx,'_lx_selected_keys'):del ctx._lx_selected_keys
            value=orig(self,attn,q,metadata,compressed_indices,source_cache=source_cache)
            _native_seen[family].add(id(attn))
            return value
        prefix=ratio and use_prefix and t==6 and self._lx_visible_prefix()
        if ratio and not (prefix or (use_sparse and t==6)):
            return orig(self,attn,q,metadata,compressed_indices,source_cache=source_cache)
        swa=metadata.swa
        cache=attn.dsa_attn.swa_cache_layer.kv_cache
        table=swa.block_table[:1]
        seq=swa.seq_lens[:1]
        sink=attn.attn_sink
        if not _seen[t]:
            print('LX_PAGED',t,swa.num_reqs,swa.num_actual_tokens,swa.num_input_tokens,
                  swa.ori_mask_mode,swa.ori_win_left,swa.ori_win_right,swa.causal,
                  [(list(x.shape),list(x.stride()),str(x.dtype)) if x is not None else None
                   for x in (q,cache,sink,seq,table,swa.ori_sparse_indices,swa.ori_topk_length)],flush=True)
        if (swa.num_reqs!=1 or swa.num_actual_tokens!=t or swa.num_input_tokens!=t
                or swa.ori_mask_mode!=(4 if t==6 else 0) or swa.ori_win_left!=127 or swa.ori_win_right!=0
                or bool(swa.causal)!=(t==6) or swa.replay_block_table is not None
                or (swa.ori_topk_length is not None)!=(t==5) or (swa.ori_sparse_indices is not None)!=(t==5)
                or getattr(attn,'packed_cache_ops',None) is not None
                or q.shape!=(t,8,512) or attn.window_size!=128 or abs(attn.softmax_scale-512**-.5)>1.e-8):
            raise ValueError('Unsupported paged SWA graph')
        def compute(src=None,pages=None,ids=None,lengths=None):
            trig=()
            if rotate:
                cos,sin=metadata.rope(attn.rotary_emb.layername,t)
                if _inverse_table is None or attn.nope_head_dim!=448 or attn.head_dim!=512:
                    raise RuntimeError('Invalid inverse RoPE projection')
                trig=(cos,sin,_inverse_table)
            if reuse and ids is not None:
                out=_group(get_forward_context(),self.role,attn.shared_state,q,cache,sink,seq,table,
                           src,pages,ratio,ids,lengths,trig)
            else:
                out=torch.ops.lxr_paged.window(q,cache,sink,seq,table,src,pages,ratio,ids,lengths,*trig)
            if rotate:
                out._lx_attn_inverse=(attn,cos.data_ptr(),sin.data_ptr(),cos.stride(),sin.stride())
            return out
        if ratio:
            if source_cache is None:
                source_cache=get_forward_context().no_compile_layers[self.long_kv_source_prefix].kv_cache
            ct=metadata.attention.block_table[:1]
            if not _compressed[ratio]:
                print('LX_PREFIX',ratio,tuple(source_cache.shape),source_cache.stride(),
                      tuple(ct.shape),ct.stride(),tuple(cache.shape),cache.stride(),flush=True)
            wait_for_device_metadata(DeviceMetadataStage.ATTENTION,id(metadata.attention.smla_metadata))
            if not prefix:
                state=attn.shared_state
                if (state.topk_lengths is None or self.topology.index_topk!=512 or compressed_indices is None
                    or compressed_indices.data_ptr()!=state.topk_indices.data_ptr()):
                    raise ValueError('Sparse attention requires sorted indices and live counts')
                out=compute(source_cache,ct,compressed_indices,state.topk_lengths[:6])
                _sparse[ratio].add(id(attn))
                return out
            out=compute(source_cache,ct)
            _compressed[ratio].add(id(attn))
            return out
        if source_cache is not None or self.role.compress_ratio in (1,2):
            raise ValueError('Unexpected compressed context in the window-only path')
        wait_for_device_metadata(DeviceMetadataStage.ATTENTION,id(swa.smla_metadata))
        out=compute()
        _seen[t].add(id(attn))
        return out
    Impl._forward_attention=run
