"""Pair exactly one Gate result with its logical consumer inside each T6 capture.
The hook is ordered after the active W1 producer so T5/prefill never change.
"""
from pathlib import Path
from collections import Counter
import os
import torch
def install():
    from vllm.config import get_current_vllm_config
    import boundary910, trace910
    cfg=get_current_vllm_config()
    assert __debug__ and cfg.load_config.load_format=='dummy' and (os.getenv('LX_SHARD8')=='1' or torch.distributed.get_world_size()==8)
    assert torch.distributed.get_world_size() in (1,2,4,8) and cfg.scheduler_config.max_num_seqs==1
    assert os.getenv('DSV41_EP_BITMAP')=='on'
    op=torch.ops.lxr_us17
    original_run=torch.ops.lxr_boundary.run
    original_choose=op.choose
    original_layer=boundary910._boundary
    original_fetch=trace910.fetch
    assert boundary910._dual_mode is None
    torch.ops.load_library(str(Path(__file__).resolve().parent/'gate/entry.so'))
    import hashlib
    here=Path(__file__).resolve().parent/'gate'
    paths={Path(v.split()[-1]).resolve() for v in Path('/proc/self/maps').read_text().splitlines() if v.endswith('/gate_q.so')}
    assert paths=={here/'gate_q.so'}
    print('NG24_SRC',*(hashlib.sha256((here/f).read_bytes()).hexdigest() for f in ('entry.so','gate_q.so')),flush=True)
    proof=os.environ['DSV41_FAST8']=='check'
    stats=Counter()
    errors={}
    if proof:errors={k:torch.zeros((),device='npu',dtype=torch.int32) for k in ('tokens','calls','nr','y','post','comb','pre','logits','scores','raw','q','s')}
    def mismatch(name,a,b):
        assert a.shape==b.shape and a.dtype==b.dtype
        errors[name].add_((a.contiguous().view(torch.uint8)!=b.contiguous().view(torch.uint8)).sum().int())
    from vllm_ascend.models.deepseek_v41.model import DeepseekV41DecoderLayer as Layer, DEEPSEEK_V4_IMAGE_SENTINEL_BASE_ID
    base=getattr(cfg.model_config.hf_text_config, 'image_sentinel_base_id',DEEPSEEK_V4_IMAGE_SENTINEL_BASE_ID)
    first=48*torch.distributed.get_rank()
    stack=[];ready=[];live=[]
    fn=Layer._forward_ffn
    def ffn(layer,x,residual,attn_mixes,input_ids,image_token_mask=None):
        nonlocal base
        if x.shape!=(6,5120) or not torch.npu.is_current_stream_capturing():
            return fn(layer,x,residual,attn_mixes,input_ids,image_token_mask)
        assert not live and input_ids.numel()==6
        base=layer.mlp.experts.router.image_sentinel_lo
        live.append(input_ids)
        try:
            return fn(layer,x,residual,attn_mixes,input_ids,image_token_mask)
        finally:
            live.pop()
    Layer._forward_ffn=ffn
    def bound(layer,x,residual,mixes,kind):
        if kind!='gate' or x.shape!=(6,5120) or not torch.npu.is_current_stream_capturing():
            return original_layer(layer,x,residual,mixes,kind)
        assert not stack and not ready
        gate=layer.mlp.gate
        assert gate.bias_vl is not None and gate.tid2eid is None
        b=gate.e_score_correction_bias
        assert b is not None and b.dtype==torch.float32 and b.numel()==384
        stack.append((id(gate),b,gate.bias_vl))
        result=original_layer(layer,x,residual,mixes,kind)
        assert result is not None and not stack and len(ready)==1
        assert ready[0][0]==id(gate) and result[1].data_ptr()==ready[0][1].data_ptr()
        return result
    def run(args,packed,ws):
        if not stack:return original_run(args,packed,ws)
        owner,bias,vision=stack.pop()
        assert not ready and ws is None and args[0].shape==(6,5120)
        assert tuple(packed.shape)==(12,320,32,16)
        out=torch.ops.lxr_gq24.serve(args,packed,bias,first,live[0],vision,base)
        nr,y,post,c,p,lg,scores,ids,bits,sx=out
        if proof:
            ref=original_run(args,packed,ws)
            for label,a,b in zip(('nr','y','post','comb','pre','logits'),out[:6],ref,strict=True):
                mismatch(label,a,b)
            ref2=original_choose(ref[-1],bias,ref[1],1,first,live[0],vision,base)
            for label,a,b in zip(('scores','raw','q','s'),out[6:],ref2,strict=True):mismatch(label,a,b)
            errors['calls'].add_(1)
        ready.append((owner,y,lg,bias,vision,out[6:]))
        stats['launch']+=1
        return out[:6]
    def choose(lg,b,x,mode,offset,tokens,v,lo):
        assert not stack and len(ready)==1 and mode==1 and first==offset and base==lo and torch.npu.is_current_stream_capturing(),(len(stack),len(ready),mode,first,offset,base,lo)
        owner,y,z,bias,vision,parts=ready.pop()
        assert vision.data_ptr()==v.data_ptr()
        if proof:
            errors['tokens'].add_((tokens.view(-1)!=live[0].view(-1)).int().sum().int())
        assert x.data_ptr()==y.data_ptr() and lg.data_ptr()==z.data_ptr()
        assert b.data_ptr()==bias.data_ptr() and owner not in boundary910._pending
        stats['take']+=1
        return tuple(parts)
    def fetch(*a,**kw):
        r=original_fetch(*a,**kw)
        assert not stack and not ready and stats==dict(launch=120,take=120),stats
        vals={k:int(v.item()) for k,v in errors.items()}
        print("NG24_TRACE",dict(stats),vals,flush=True)
        if proof:assert vals['calls'] and not any(v for k,v in vals.items() if k!='calls')
        r['hooks']['gate8']=dict(captures=dict(stats),audit=vals)
        return r
    op.choose=choose
    torch.ops.lxr_boundary.run=run
    boundary910._boundary=bound
    trace910.fetch=fetch
