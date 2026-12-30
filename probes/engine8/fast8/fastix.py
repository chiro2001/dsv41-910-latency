"""Replace C2, C1 source and C1 consumers only in the verified T6 graph."""
from pathlib import Path
import torch,os


def install():
    import trace910
    from vllm.config import get_current_vllm_config
    from vllm_ascend.models.deepseek_v41 import indexer as mod
    from collections import Counter
    cfg=get_current_vllm_config()
    assert __debug__ and cfg.load_config.load_format=='dummy' and cfg.scheduler_config.max_num_seqs==1
    assert cfg.model_config.max_model_len==8192
    assert torch.distributed.get_world_size() ==8
    mode=os.environ['DSV41_FAST8']
    assert mode in ('check','on')
    audit=mode=='check'
    seen=Counter()
    checks={k:torch.zeros((),device='npu',dtype=torch.int64) for k in ('meta','qli','sorted','lengths','positions','counts','calls')} if audit else {}
    def diff(key,x,y):
        assert x.numel()==y.numel() and x.dtype==y.dtype,(key,x.shape,y.shape,x.dtype,y.dtype)
        checks[key].add_((x.flatten()!=y.flatten()).long().sum())
    torch.ops.load_library(str(Path(__file__).parent/'index/entry.so'))
    native=torch.ops._C_ascend.npu_quant_lightning_indexer_v3
    from vllm_ascend.models.deepseek_v41.indexer import DeepseekV41Indexer
    stack=[]

    # One C1 source followed by four consumers on the same stream.
    meta=torch.ops._C_ascend.npu_quant_sparse_lightning_indexer_metadata
    plan=[]
    def identity(t):
        if isinstance(t,torch.Tensor):
            return (t.data_ptr(),t.shape,t.stride(),t.dtype,t.device)
        return t
    def qsli(*args,**kw):
        if (not stack or not torch.npu.is_current_stream_capturing() or
                args!=(32,1,128,512,2) or kw.get('cmp_ratio')!=1 or kw.get('max_seqlen_q')!=6 or
                kw.get('batch_size')!=1):
            return meta(*args,**kw)
        rec,=plan
        sig=(torch.npu.current_stream().npu_stream,args,tuple((k,identity(v)) for k,v in kw.items()))
        assert rec[0] in (None,sig) and rec[3]<4
        hit=rec[0] is not None
        if not hit:
            rec[0]=sig
            rec[1]=meta(*args,**kw)
            rec[2]=(args,kw)
            assert rec[1].shape==(1024,) and rec[1].dtype==torch.int32
        elif audit:
            ref=meta(*args,**kw)
            diff('meta',rec[1],ref)

        rec[3]+=1
        if rec[3]==4:plan.clear()
        return rec[1]
    torch.ops._C_ascend.npu_quant_sparse_lightning_indexer_metadata=qsli



    # The candidate emits sorted positions and lengths without the separate gather.
    orig=DeepseekV41Indexer.select_projected
    original_prepare=mod.prepare_indexer_indices
    def select(mod,query,weights,positions,*a,**kw):
        if not torch.npu.is_current_stream_capturing() or positions.shape!=(6,):
            return orig(mod,query,weights,positions,*a,**kw)
        dest=kw.get('indices_output')
        length=kw.get('topk_lengths')
        rec=[positions,dest,length,None]
        stack.append(rec)
        try:
            result=orig(mod,query,weights,positions,*a,**kw)
            assert rec[3] is None
            return result
        finally:
            assert stack.pop() is rec

    def prepared(selected,positions,ratio,*,indices_output=None,lengths_output=None):
        if not stack or stack[-1][3] is None:
            return original_prepare(selected,positions,ratio,indices_output=indices_output,lengths_output=lengths_output)
        rec=stack[-1]
        pp,out,ln,(ptr,expected)=rec
        assert ptr==selected.data_ptr() and ratio==expected
        assert pp.data_ptr()==positions.data_ptr() and out.data_ptr()==indices_output.data_ptr() and ln.data_ptr()==lengths_output.data_ptr()
        rec[3]=None
        if audit:
            ri,rl=torch.empty_like(out),torch.empty_like(ln)
            original_prepare(selected,positions,ratio,indices_output=ri,lengths_output=rl)
            diff('positions',out,ri)
            diff('counts',ln,rl)
        return out
    DeepseekV41Indexer.select_projected=select
    mod.prepare_indexer_indices=prepared
    def qli(q,k,w,scale,ks,topk,block,**kw):
        cm=kw['candidate_mode']
        if (not torch.npu.is_current_stream_capturing() or q.shape!=(6,32,128) or
          not (cm in (1,2) or (cm==3 and kw['cmp_ratio']==2))):
            return native(q,k,w,scale,ks,topk,block,**kw)
        assert topk==512 and block==2 and kw['candidate_topk_blocks']==2048 and kw['candidate_block_size']==8
        assert kw['layout_q']=='TND' and kw['layout_k']=='PA_BBND' and kw['mask_mode']==3 and kw['max_seqlen_q']==6
        assert kw['block_table'].shape==(1,64)
        assert (cm,kw['cmp_ratio'],k.size(1)) in ((1,1,128),(2,1,128),(3,2,64))
        if cm==1:
            assert not plan
            plan.append([None,None,None,0])
        seen[cm]+=1
        length=kw['seqused_k']
        res=kw['cmp_residual_k'] if cm==3 else length
        if cm==2:
            cand,cl=kw['candidate_topk_index'],kw['candidate_block_length']
        else:
            cand=length.new_empty(6,1,2048)
            cl=length.new_empty(6,1)
        pos,out,ln,status=stack[-1]
        assert status is None and out is not None and ln is not None
        tab=kw['block_table']

        _,ids,blocks,lengths=torch.ops.lx_ixsort.run(q,k,w,scale,ks,tab,length,res,cand,cl,kw['metadata'],pos,out,ln,4 if cm==1 else 0,None,None)
        stack[-1][3]=(ids.data_ptr(),kw['cmp_ratio'])
        if audit:
            r=native(q,k,w,scale,ks,topk,block,**kw)
            diff('qli',ids,r[0])
            checks['calls'].add_(1)
            if cm==1:
                diff('sorted',blocks,r[2])
                diff('lengths',lengths,r[3])
        if cm==1:return ids,None,blocks,lengths
        return ids,None,None,None
    torch.ops._C_ascend.npu_quant_lightning_indexer_v3=qli
    old=trace910.fetch
    def fetch(*a,**kw):
        v=old(*a,**kw)
        data={k:int(x.item()) for k,x in checks.items()}
        print('IX1_TRACE',dict(seen),data,flush=True)
        assert not stack and not plan
        if audit:assert not any(v for k,v in data.items() if k!='calls'),data
        assert dict(seen)=={3:3,1:2,2:8}
        v['hooks']['ix1']=dict(audit=data,captures=dict(seen))
        return v
    trace910.fetch=fetch
