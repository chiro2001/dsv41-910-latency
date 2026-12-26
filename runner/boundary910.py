"""T6/T5 mHC consumers for the v0.35 DeepSeek V4.1 decode graphs."""
import os
from pathlib import Path
import torch
import torch_npu as npu

_ready = {'qa':set(),'gate':set()}
_seen = {'qa':set(),'gate':set()}
_pending = {}
_dual_mode = None
_piece = False
_sio = None  # Only the local two-DIE dummy probe sets this hook.
_quantized = {}
_reused = {'routed':set(),'shared':set()}


def coverage():
    if _pending or _quantized:
        raise RuntimeError('Missing mHC projection consumer')
    stats={s:dict(ready=len(_ready[s]), captured=len(_seen[s])) for s in _ready}
    if _piece:stats['piece']=len(_seen['qa'])
    if _dual_mode is not None:
        stats['dual']=dict(mode=_dual_mode,**{s:len(v) for s,v in _reused.items()})
    return stats


def consume_quant(x,branch):
    payload=_quantized.pop(branch,None)
    if payload is None:
        return None
    owner,y,q,scale=payload
    if (x.data_ptr()!=y.data_ptr() or x.shape!=y.shape or x.dtype!=y.dtype or
            not x.is_contiguous() or not torch.npu.is_current_stream_capturing()):
        raise RuntimeError('Wrong mHC quantized consumer for '+branch)
    _reused[branch].add(owner)
    return q,scale


def consume(module,x,op):
    item = _pending.pop(id(module),None)
    if item is None:
        return None
    y,projected = item
    # The attention and MoE code takes a view of the normalized activation.
    # No alias of any other layer may consume the precomputed projection.
    if (x.shape!=y.shape or x.data_ptr()!=y.data_ptr() or x.dtype!=y.dtype
        or not x.is_contiguous() or not torch.npu.is_current_stream_capturing()):
        raise RuntimeError('Wrong mHC consumer for '+op)
    _seen[op].add(id(module))
    return projected


def _args(layer,op):
    if op=='qa':
        return (layer.hc_attn_fn,layer.hc_attn_scale,layer.hc_attn_base,layer.input_layernorm.weight)
    return (layer.hc_ffn_fn,layer.hc_ffn_scale,layer.hc_ffn_base,layer.post_attention_layernorm.weight)


def _prepare(layer,t,op,index):
    from mhc.exact.fast import fused_mhc
    if (layer.hc_mult!=4 or layer.hc_sinkhorn_iters!=20 or layer.norm_eps!=1.e-20 or layer.hc_eps!=1.e-6
        or layer.use_sequence_parallel or layer.use_deepgemm_mega_mhc):
        raise ValueError('Unsupported mHC configuration')
    if op=='qa':
        consumer=layer.self_attn
        weight,ws=consumer._lx_pair
        if weight.shape!=(5120,1792) or weight.dtype!=torch.int8:
            raise ValueError('Unexpected Q_A/KV projection')
        nd=npu.npu_format_cast(weight,2)
        packed=torch.nn.functional.pad(nd,(0,32)).view(160,32,19,96).permute(2,0,3,1).contiguous()
        ws=ws.reshape(-1).contiguous()
    else:
        consumer=layer.mlp.gate
        weight=consumer.weight
        if (weight.shape!=(384 if t==6 else 128,5120) or weight.dtype!=torch.bfloat16
            or consumer.bias is not None or consumer.return_bias or consumer.out_dtype!=torch.float32):
            raise ValueError(('Unexpected gate',weight.shape,weight.dtype))
        nd=npu.npu_format_cast(weight,2) if npu.get_npu_format(weight)!=2 else weight
        packed=nd.contiguous().view(-1,32,320,16).transpose(1,2).contiguous()
        ws=None
    dev=weight.device
    gen=torch.Generator(device=dev).manual_seed(2612+index)
    def rand(*shape):
        return torch.randn(*shape,device=dev,dtype=torch.float32,generator=gen)
    # Keep the existing matched mHC 204 as the reference for each boundary.
    for amplitude in (1.,0.03125):
        x=(rand(t,5120)*amplitude).bfloat16()
        r=(rand(t,4,5120)*amplitude).bfloat16()
        inp=[x,r,rand(t,4).sigmoid(),rand(t,4).sigmoid()*2,rand(t,4,4).softmax(-1),*_args(layer,op)]
        ref=list(fused_mhc(*inp))
        if op=='qa':
            q,s=npu.npu_dynamic_quant(ref[1])
            ref.extend([q,s,npu.npu_quant_matmul(q,weight,ws,pertoken_scale=s,output_dtype=torch.bfloat16)])
        else:
            ref.append(consumer(ref[1]))
        if _dual_mode is not None and op=='gate' and t==6:
            ref.extend(torch.ops.lxr_nz8.quantize(ref[1],1))
            ref.extend(npu.npu_dynamic_quant(ref[1]))
            out=torch.ops.lxr_boundary.dual(inp,packed,_dual_mode)
        else:
            run=torch.ops.lxr_boundary.piece if _piece and op=='qa' else torch.ops.lxr_boundary.run
            out=run(inp,packed,ws)
        if len(out)!=len(ref):
            raise RuntimeError('Unexpected number of mHC outputs')
        for i,(a,b) in enumerate(zip(ref,out)):
            if a.dtype!=b.dtype or not torch.equal(a.cpu(),b.cpu()) or not torch.isfinite(a).all().item():
                raise RuntimeError(('mHC projection mismatch',t,index,op,i,a.shape,b.shape,
                                    (a!=b).sum().item(),(a.float()-b.float()).abs().max().item()))
    if op=='gate':
        old=consumer.forward
        def gate(x):
            value=consume(consumer,x,'gate')
            return old(x) if value is None else value
        consumer.forward=gate
    _ready[op].add(id(consumer))
    setattr(layer,'_lx_boundary_'+op,(consumer,t,packed,ws))


def _boundary(layer,x,residual,mixes,op):
    state=getattr(layer,'_lx_boundary_'+op,None)
    if (state is None or not torch.npu.is_current_stream_capturing() or x.shape!=(state[1],5120)
        or x.dtype!=torch.bfloat16 or residual.dtype!=x.dtype):
        return None
    consumer,_,packed,ws=state
    inputs=[x,residual,mixes.pre,mixes.post,mixes.comb,*_args(layer,op)]
    if not all(z.is_contiguous() for z in inputs):
        return None
    if id(consumer) in _pending:
        raise RuntimeError('Unused projection before next mHC boundary')
    if _sio is not None:
        assert _piece and _dual_mode is None
        nr,y,post,comb,pre,*extra=_sio.boundary(layer,inputs,packed,ws)
        value=extra[-1]
    elif _dual_mode is not None and op=='gate' and state[1]==6:
        if _quantized:
            raise RuntimeError('Unused quantized activations')
        nr,y,post,comb,pre,value,q,s,sq,ss=torch.ops.lxr_boundary.dual(inputs,packed,_dual_mode)
        _quantized['routed']=(id(consumer),y,q,s)
        _quantized['shared']=(id(consumer),y,sq,ss)
    else:
        run=torch.ops.lxr_boundary.piece if _piece and op=='qa' else torch.ops.lxr_boundary.run
        nr,y,post,comb,pre,*extra=run(inputs,packed,ws)
        value=extra[-1]
    _pending[id(consumer)]=(y,value)
    return nr,y,post,comb,pre


def install():
    global _dual_mode,_piece
    _piece=os.getenv('LX_REUSE')=='1'
    from vllm_ascend.models.deepseek_v41.model import DeepseekV41DecoderLayer as Layer, MHCMixes
    from vllm_ascend.worker.v2.model_runner import NPUModelRunner as Runner
    import qkv910
    qkv910._boundary_qa=consume
    lib='boundary.so'
    if 'LX_DUAL_MODE' in os.environ:
        if (os.getenv('LX_NZ8')!='1' or os.getenv('LX_BOUNDARY')!='both' or
                os.getenv('LX_TP8_W2_PAD')!='1' or os.getenv('LX_SHARE_MODE')!='1,1'):
            raise ValueError('Dual quantization needs TP8, W2 K=320, W8 shared MLP and mHC projections')
        _dual_mode=int(os.environ['LX_DUAL_MODE'])
        if _dual_mode not in range(6):
            raise ValueError('Invalid dual quantizer mode')
        import nz8910,share8
        nz8910._from_gate=share8._from_gate=consume_quant
    torch.ops.load_library(str(Path(__file__).resolve().parents[1]/'qkv/build'/lib))
    load=Runner.load_model
    attn=Layer._try_fuse_attention_input
    ffn=Layer._forward_ffn
    mode=os.environ['LX_BOUNDARY']
    if mode not in ('qa','gate','both'):
        raise ValueError('Unexpected mHC projection mode')
    @torch.inference_mode()
    def loaded(self,*args,**kwargs):
        result=load(self,*args,**kwargs)
        for model,t,total in [(self.model,6,40),(self.speculator.model,5,3)]:
            layers=[m for m in model.modules() if isinstance(m,Layer)]
            if len(layers)!=total:
                raise ValueError(('Decoder layer count',len(layers),total))
            for i,m in enumerate(layers):
                if mode!='gate' and i and m.engram is None:
                    _prepare(m,t,'qa',i)
                if mode!='qa':
                    _prepare(m,t,'gate',i)
        print('LX_BOUNDARY ready',coverage(),flush=True)
        return result
    def attention(layer,x,residual,ffn_mixes,mhc_state):
        out=_boundary(layer,x,residual,ffn_mixes,'qa')
        if out is None:
            return attn(layer,x,residual,ffn_mixes,mhc_state)
        r,y,post,comb,pre=out
        return r,(y,MHCMixes(pre=pre,post=post,comb=comb))
    def mlp(layer,x,residual,attn_mixes,input_ids,image_token_mask=None):
        out=_boundary(layer,x,residual,attn_mixes,'gate')
        if out is None:
            return ffn(layer,x,residual,attn_mixes,input_ids,image_token_mask)
        r,y,post,comb,pre=out
        if _sio is not None:
            _sio.begin_mlp(layer)
        y=layer.mlp(y,input_ids=input_ids,already_sequence_parallel=False)
        if _sio is not None:
            _sio.end_mlp(layer,y)
        if id(layer.mlp.gate) in _pending:
            raise RuntimeError('The MoE module bypassed the fused gate')
        if _quantized:
            raise RuntimeError('Unused quantized data after mHC')
        return r,y,MHCMixes(pre=pre,post=post,comb=comb)
    Runner.load_model=loaded
    Layer._try_fuse_attention_input=attention
    Layer._forward_ffn=mlp
