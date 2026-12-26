"""BS1 table of native SMLA and QLI decisions indexed by device seq_len.
Only decode (one unpadded T6 or one T5) qualifies. No position extrapolation.
No cross-worker, cross-checkpoint, or on-disk cache is used.
"""
import os
import torch
import time
import triton
import triton.language as tl

_lookups=set()

@triton.jit
def _plan_lookup(table, out, lengths, residual, CAP:tl.constexpr, C2:tl.constexpr):
    i=tl.load(lengths)
    if C2:
        i=2*i+tl.load(residual)
    i=tl.maximum(0,tl.minimum(i,CAP))
    j=tl.arange(0,1024)
    tl.store(out+j,tl.load(table+i*1024+j))


def install():
    from vllm.config import get_current_vllm_config
    cfg=get_current_vllm_config()
    cap=cfg.model_config.max_model_len
    if cfg.scheduler_config.max_num_seqs!=1 or cap>16384 or cfg.parallel_config.prefill_context_parallel_size!=1:
        raise ValueError('meta910 requires static BS1, no PCP and cap <= 16384')
    if getattr(cfg.cache_config,'swa_bounded_replay',False):
        raise ValueError('meta910 requires unrebased visible lengths')
    profiles={}
    printed=set()
    verify=os.getenv('LX_META_TEST','0')=='1'
    stage=os.getenv('LX_META_MODE','table')

    def build(op,args,kw,kind,n):
        t=time.perf_counter()
        key='seqused_ori_kv' if kind=='smla' else 'seqused_k'
        dev=kw[key].device
        ratio=kw.get('cmp_ratio',0)
        cu=torch.tensor([0,n],dtype=torch.int32,device=dev)
        ids=torch.arange(cap+1,device=dev,dtype=torch.int32).clamp_min_(n)
        cmp=ids if ratio==1 else (ids//2 if ratio==2 else None)
        residual=ids%2 if ratio==2 else None
        top=kw.get('ori_topk_length')
        lens=None
        if top is not None:
            assert n==5 and top.numel()==5
            lens=ids.clamp_max(133).reshape(-1,1).expand(-1,5).contiguous().to(top.dtype)
        candidate=kw.get('candidate_block_length')
        blocks=None
        if candidate is not None:
            assert kind=='qsli' and ratio==1 and n==6 and candidate.numel()==6
            # The 910 QLI candidate producer writes min(2048, ceil(visible / 8))
            # per causal query row, including when a block is partially filled.
            off=torch.arange(1-n,1,device=dev,dtype=torch.int32)
            blocks=((ids[:,None]+off[None,:]+7)//8).clamp_(0,2048).to(candidate.dtype)
        common=kw.copy()
        common['cu_seqlens_q']=cu
        table=torch.empty((cap+1,1024),dtype=torch.int32,device=dev)
        for b in range(0,cap+1,128):
            rows=[]
            for i in range(b,min(cap+1,b+128)):
                if kind=='smla':
                    common['seqused_ori_kv']=ids[i:i+1]
                    common['seqused_cmp_kv']=cmp[i:i+1] if cmp is not None else None
                    common['cmp_residual_kv']=residual[i:i+1] if residual is not None else None
                    if lens is not None:
                        common['ori_topk_length']=lens[i].view_as(top)
                else:
                    if blocks is not None:
                        common['candidate_block_length']=blocks[i].view_as(candidate)
                    common['seqused_k']=cmp[i:i+1]
                    common['cmp_residual_k']=residual[i:i+1] if residual is not None else None
                row=op(*args,**common)
                assert row.dtype==torch.int32 and row.shape==(1024,),row.shape
                rows.append(row)
            table[b:b+len(rows)].copy_(torch.stack(rows))
        # Installed Arch22 ABI reserves 1024 words. SmlaMetadata stores
        # 36*9 + 72*8, QliV2Metadata stores 36*8 + 72*8. Ignore and clear
        # the unwritten tail of the return buffer.
        table[:,900 if kind=='smla' else 864:].zero_()
        torch.npu.synchronize()
        print('LX_META built',kind,n,ratio,cap,'seconds',round(time.perf_counter()-t,3),flush=True)
        return table

    def wrap(kind,name):
        op=getattr(torch.ops._C_ascend,name)
        def patched(*args,**kw):
            n=kw.get('max_seqlen_q',0)
            if n not in (6,5) or kw.get('batch_size')!=1 or kw.get('layout_q')!='TND':
                return op(*args,**kw)
            which='seqused_ori_kv' if kind=='smla' else 'seqused_k'
            seq=kw.get(which)
            if seq is None or seq.numel()!=1:return op(*args,**kw)
            # TND+PA with explicit seqused: the A3 metadata implementation reads
            # each actual length from the tensor, not the per-launch upper bound.
            if kw.get('layout_k',kw.get('layout_kv'))!='PA_BBND':return op(*args,**kw)
            if kind=='qsli':
                cs=kw.get('candidate_block_length')
                if (cs is None or cs.numel()!=6 or kw.get('cmp_ratio')!=1 or kw.get('mask_mode')!=3
                        or n!=6 or cs.dtype!=torch.int32):
                    return op(*args,**kw)
            raw=kw
            kw=dict(kw)
            r=kw.get('cmp_ratio',0)
            if kind=='smla':
                kw.update(max_seqlen_ori_kv=cap,max_seqlen_cmp_kv=cap//r if r else 0)
            else:
                kw.update(max_seqlen_k=cap//r)
            desc=tuple((k,(tuple(v.shape),str(v.dtype)) if isinstance(v,torch.Tensor) else v) for k,v in kw.items())
            signature=(kind,args,desc)
            active=torch.npu.is_current_stream_capturing()
            if (signature,active) not in printed:
                print('LX_META call',active,signature,flush=True)
                printed.add((signature,active))
            if stage=='probe':return op(*args,**kw)
            if kw.get('ori_topk_length') is not None and (n!=5 or kw['ori_topk_length'].numel()!=5):
                return op(*args,**kw)
            if (kind=='qli' and n!=6) or (n==5 and kw.get('ori_topk_length') is None):
                return op(*args,**kw)
            if signature not in profiles:
                if active:
                    print('LX_META uncached capture',kind,n,flush=True)
                    return op(*args,**kw)
                profiles[signature]=build(op,args,kw,kind,n)
            table=profiles[signature]
            out=torch.empty_like(table[0])
            residual=kw.get('cmp_residual_k') if kind=='qli' else None
            _plan_lookup[(1,)](table,out,seq,residual if residual is not None else seq,cap,residual is not None)
            _lookups.add(kind+str(n))
            if verify and not active:
                native=op(*args,**raw)
                q=kw['cu_seqlens_q'].cpu().tolist()
                j=int(seq[0]) if residual is None else int(seq[0])*2+int(residual[0])
                width=900 if kind=='smla' else 864
                diff=(native[:width].cpu()!=out[:width].cpu()).nonzero().flatten().tolist()
                if j>=n and q==[0,n] and diff:
                    raise AssertionError((kind,n,j,diff[:12]))
                print('LX_META CHECK',kind,kw['cmp_ratio'],q,j,'diff',len(diff),diff[:16],flush=True)
            return out
        patched.__wrapped__=op
        setattr(torch.ops._C_ascend,name,patched)
    wrap('smla','npu_sparse_flash_mla_metadata')
    wrap('qli','npu_quant_lightning_indexer_v2_metadata')
    if os.getenv('LX_QSLI_TABLE','0')=='1':
        c=cfg.model_config.hf_text_config
        assert c.candidate_topk_blocks==2048 and c.candidate_block_size==8
        wrap('qsli','npu_quant_sparse_lightning_indexer_metadata')
