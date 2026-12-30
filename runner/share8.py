"""Queue-safe TP8 W8A8 shared MLP at T5/T6. Preserve the native quantizers."""
import os
from pathlib import Path

import torch
import torch_npu as n

_ready={}
_active=set()
_captured=set()
_from_gate=None
_merged=set()
_overlap=None


def coverage():
    stats=dict(ready=len(_ready),captured=len(_captured),active=len(_active))
    if _merged:stats.update(add=len(_merged))
    if _overlap is not None:
        stats['overlap']=_overlap.coverage()
        if _overlap.ep_d84:
            stats['d84_t6']=len(_overlap.d84_layers)
    return stats


def _pack(w,width):
    k,d=w.shape
    if w.dtype!=torch.int8 or w.device.type!='npu' or k%32 or d%width:
        raise ValueError('Unexpected TP8 W8A8 shared layout')
    z=n.npu_format_cast(w,2)
    return z.view(k//32,32,d//width,width).permute(2,0,3,1).contiguous()


def _swiglu(self,raw,sx):
    return torch.ops._C_ascend.npu_dequant_swiglu_quant(
        x=raw,weight_scale=self.layer.gate_up_proj.weight_scale_fp32,activation_scale=sx,
        activate_left=True,quant_mode=1,swiglu_mode=1,clamp_limit=self.swiglu_limit)


def _forward(self,x,state,verify=False,routed=None,hold=None):
    u,d,up,down=state
    if x.shape[0]==6 and _overlap is not None and (_overlap.tp or _overlap.ep_d84):
        u,d=_overlap.modes
    a,b=self.layer.gate_up_proj,self.layer.down_proj
    prior=_from_gate(x,'shared') if _from_gate is not None else None
    q,s=n.npu_dynamic_quant(x) if prior is None else prior
    if hold is not None and prior is not None:
        # The gate produced these on the parent stream. They must stay live
        # there until the consumer stream has joined the parent.
        hold.extend((q,s))
    raw=torch.ops.lxr_d84.up(q,up,12) if u==12 else torch.ops.lxr_share8.up(q,up,u)
    act,scale=_swiglu(self,raw,s)
    if d==4:
        if routed is not None or x.shape!=(6,5120) or u not in (12,17) or not _overlap.ep_d84:
            raise ValueError('D84 requires an independent T6 shared branch')
        out=torch.ops.lxr_d84.down(act,down,b.weight_scale,scale,4)
    else:
        out=torch.ops.lxr_share8.down(act,down,b.weight_scale,scale,d,routed)
    if verify:
        ref=n.npu_quant_matmul(q,a.weight,a.weight_scale,output_dtype=torch.int32)
        ra,rs=_swiglu(self,ref,s)
        y=n.npu_quant_matmul(ra,b.weight,b.weight_scale,pertoken_scale=rs,output_dtype=torch.bfloat16)
        if os.getenv('LX_SHARE_ADD')=='1':
            added=torch.ops.lxr_share8.down(act,down,b.weight_scale,scale,state[1],x)
            if not torch.equal(added.cpu(),(y+x).cpu()) or not torch.isfinite(added).all().item():
                raise RuntimeError('Shared BF16 add validation failed')
        for name,v,w in [('up',raw,ref),('act',act,ra),('scale',scale,rs),('down',out,y)]:
            if not torch.equal(v.cpu(),w.cpu()) or not torch.isfinite(v).all().item():
                raise RuntimeError('TP8 shared validation failed for '+name)
    return out


def _prepare(self,u,d):
    a,b=self.layer.gate_up_proj,self.layer.down_proj
    if (a.weight.shape!=(5120,576) or b.weight.shape!=(288,5120) or b.weight_scale.dtype!=torch.bfloat16
        or self.multistream_overlap or self.situ_activation is not None or self.swiglu_limit!=10.
        or self.swiglu_alpha!=1. or self.swiglu_beta!=0. or self.parallel_mode().name!='TENSOR_PARALLEL'
        or self._select_mlp_path().name!='A8_INT_FUSED'):
        raise ValueError(('Unexpected TP8 W8 shared layer',a.weight.shape,b.weight.shape,b.weight_scale.dtype,
                          self.parallel_mode().name,self._select_mlp_path().name,self.swiglu_limit,
                          self.swiglu_alpha,self.swiglu_beta))
    width=32 if u<6 else 48 if u==7 else 64
    state=(u,d,_pack(a.weight,width),_pack(b.weight,256))
    gen=torch.Generator(device=a.weight.device).manual_seed(6900+len(_ready))
    for t in (5,6):
        x=torch.randn((t,5120),device=a.weight.device,generator=gen,dtype=torch.float32).bfloat16()
        _forward(self,x,state,verify=True)
    _ready[id(self)]=state


class _SharedBranch:
    """One captured local W8 branch per MoE layer. No HCCL on the side stream."""
    def __init__(self):
        self.stream=None
        self.pending=None
        self.combined=None
        self.seen=set()
        self.hold=[]
        self.tp=os.getenv('LX_TP_OVERLAP')=='1'
        # The engine clears inherited LX_* variables before configuring its profile.
        self.ep_d84=os.getenv('DSV41_EP_SHARED_D84')=='1'
        if self.ep_d84:
            self.d84_layers=set()
            grid=os.getenv('LX_KERNEL_CORES')
            shard=(os.getenv('LX_SHARD8')=='1' and os.getenv('LX_SHARD_PREPARE') in ('1','2','4')
                   and os.getenv('LX_SHARD_LAYOUT','ep')=='ep' and not os.getenv('LX_SHARD_SUM')
                   and os.getenv('DSV41_SCALE_A3')=='1')
            if (self.tp or grid not in ('20','24') or os.getenv('LX_EP_OVERLAP')!='1'
                    or (os.getenv('LX_A3_EP_ALLGATHER')=='1' or shard)!=(grid=='24')
                    or os.getenv('LX_SHARE_MODE')!='1,1'
                    or os.getenv('LX_TAIL')!='1' or os.getenv('DSV41_REAL_BENCH')!='1'):
                raise ValueError('D84 requires the matching A2 or A3 EP8 T6 overlap benchmark')
            torch.ops.load_library(str(Path(__file__).resolve().parents[1]/'d84/op.so'))
            self.modes=(17,4) if grid=='24' else (12,4)
            print('LX_EP_SHARED_D84 T6 shared',6 if grid=='24' else 2,2,flush=True)
        if self.tp:
            import nz8910
            grid=nz8910._core_plan
            if not grid or not nz8910._overlap:
                raise RuntimeError('Missing split W4/W8 expert plan')
            self.modes=(17,5) if grid['grid']==24 else (15,7)

    def start(self,runner,payload,submitted):
        shared=runner.ascend_shared_experts
        if id(shared) not in _ready or not torch.npu.is_current_stream_capturing():
            return
        x=payload.hidden_states
        if x.ndim!=2 or x.shape[0] not in (5,6):
            return
        state=_ready[id(shared)]
        if (self.pending is not None or self.combined is not None or submitted is not None
            or payload.is_gathered or not runner._shared_gate_add_enabled or self.hold or ((_from_gate is not None)!=self.tp)
            or shared._select_mlp_path().name!='A8_INT_FUSED' or shared.multistream_overlap
            or x.shape[1]!=5120 or not x.is_contiguous() or x.dtype!=torch.bfloat16
            or x.device!=state[2].device):
            raise RuntimeError('Expected an independent local MoE shared branch')
        if self.stream is None:
            self.stream=torch.npu.Stream()
        parent=torch.npu.current_stream()
        self.stream.wait_stream(parent)
        with torch.npu.stream(self.stream):
            value=_forward(shared,x,state,hold=self.hold)
            if self.ep_d84 and x.size(0)==6:
                self.d84_layers.add(id(shared))
        # Keep the parent input and branch result alive until the consuming
        # stream has enqueued the sum. A later launch waits on that same stream.
        self.pending=(runner.routed_experts,shared,x,value,parent)

    def join(self,layer,x):
        if self.pending is None:
            raise RuntimeError('Missing MoE shared branch')
        owner,_,original,value,parent=self.pending
        if (owner is not layer or self.combined is not None or original.data_ptr()!=x.data_ptr()
            or original.shape!=x.shape or parent!=torch.npu.current_stream()):
            raise RuntimeError('Mismatched MoE branch input, expert or stream')
        parent.wait_stream(self.stream)
        return value

    def finish(self,shared,x,result):
        if self.pending is None or self.combined is None:
            raise RuntimeError('Missing MoE fused shared output')
        _,expected,original,_,parent=self.pending
        if (shared is not expected or original.data_ptr()!=x.data_ptr()
            or result.data_ptr()!=self.combined.data_ptr() or parent!=torch.npu.current_stream()):
            raise RuntimeError('MoE output changed before the shared result was consumed')
        if len(self.hold)!=(2 if self.tp and x.size(0)==6 else 0):
            raise RuntimeError('Missing shared activation or scale')
        self.hold.clear()
        self.seen.add(id(shared))
        self.pending=self.combined=None
        return result

    def coverage(self):
        if self.pending is not None or self.combined is not None or self.hold:
            raise RuntimeError('Unconsumed shared MoE branch')
        return len(self.seen)


def install():
    global _overlap
    from vllm_ascend.ops.fused_moe.shared_experts import AscendSharedExperts as S
    from vllm_ascend.worker.v2.model_runner import NPUModelRunner as R
    u,d=map(int,os.environ.get('LX_SHARE_MODE','1,1').split(','))
    if u not in (1,3,7,11) or d not in (1,3):
        raise ValueError('Unknown TP8 shared mode')
    torch.ops.load_library(str(Path(__file__).resolve().parents[1]/'qkv/build/share8.so'))
    merge=os.getenv('LX_SHARE_ADD')=='1'
    if merge:
        from vllm_ascend.ops.fused_moe.fused_moe import AscendMoERunner as Runner
        enabled=Runner._shared_gate_add_enabled.fget
        def gate_add(self):
            shared=getattr(self,'ascend_shared_experts',None)
            if id(shared) not in _ready or not torch.npu.is_current_stream_capturing():
                return enabled(self)
            if (self._megamoe_shared_expert_fused or not self._plain_tail_add
                or shared.parallel_mode().name!='TENSOR_PARALLEL' or shared.multistream_overlap
                or self.routed_scaling_factor!=1 or self.routed_output_transform is not None
                or self.moe_config.hidden_dim!=5120 or self.moe_config.hidden_dim_unpadded not in (0,5120)
                or getattr(shared.layer,'expert_gate',None) is not None or self._fused_output_is_reduced):
                raise ValueError(('Unsupported shared add',self._plain_tail_add,self.routed_scaling_factor,
                                  self.moe_config.hidden_dim,self.moe_config.hidden_dim_unpadded,
                                  self._fused_output_is_reduced))
            return True
        Runner._shared_gate_add_enabled=property(gate_add)
    tp_overlap=os.getenv('LX_TP_OVERLAP')=='1'
    if tp_overlap and (not merge or os.getenv('LX_NZ8')!='1' or os.getenv('LX_DUAL_MODE')!=('6' if os.getenv('LX_TAIL')=='1' else '4')
                       or (u,d)!=(1,1) or os.getenv('LX_STREAM_EP')=='1'):
        raise ValueError('TP8 overlap needs the K320 dual quantizer and 32-column W8 up weights')
    if os.getenv('LX_EP_OVERLAP')=='1':
        if not merge or os.getenv('LX_STREAM_EP')!='1' or os.getenv('LX_DUAL_MODE'):
            raise ValueError('Shared overlap requires EP8 local experts and the fused add')
    if tp_overlap or os.getenv('LX_EP_OVERLAP')=='1':
        _overlap=_SharedBranch()
        prepare=Runner._prepare_router_and_milestones
        def start(self,payload,*args,**kwargs):
            result=prepare(self,payload,*args,**kwargs)
            _overlap.start(self,payload,result[3])
            return result
        Runner._prepare_router_and_milestones=start
    modules=[]
    init,orig,load=S.__init__,S.forward,R.load_model
    def construct(self,*args,**kwargs):
        init(self,*args,**kwargs)
        modules.append(self)
    @torch.inference_mode()
    def loaded(self,*args,**kwargs):
        result=load(self,*args,**kwargs)
        if len(modules)!=43:
            raise ValueError(('TP8 shared layer count',len(modules)))
        for m in modules:
            _prepare(m,u,d)
        print('LX_SHARE validated',len(_ready),'modes',u,d,flush=True)
        modules.clear()
        return result
    def run(self,prepared_input,milestones,defer_output_wait=False,submitted_gate_up=None,
            early_reduce_scatter=False,routed_output=None,routed_output_is_reduced=False):
        state=_ready.get(id(self))
        x=prepared_input.hidden_states
        add=merge and routed_output is not None and state is not None
        if add and (not torch.npu.is_current_stream_capturing() or routed_output_is_reduced
                    or routed_output.dtype!=torch.bfloat16 or routed_output.shape!=x.shape or defer_output_wait):
            raise ValueError('Expected local BF16 routed result before TP reduction')
        if (state and submitted_gate_up is None and (routed_output is None or add) and not early_reduce_scatter
            and not self.multistream_overlap and not prepared_input.is_gathered
            and self._select_mlp_path().name=='A8_INT_FUSED'
            and x.ndim==2 and x.shape[0] in (5,6) and x.shape[1]==5120 and x.is_contiguous()
            and x.dtype==torch.bfloat16 and x.device==state[2].device):
            if _overlap is not None and add:
                out=_overlap.finish(self,x,routed_output)
            else:
                out=_forward(self,x,state,routed=routed_output)
            if add:_merged.add(id(self))
            _active.add(id(self))
            if torch.npu.is_current_stream_capturing():
                _captured.add(id(self))
            return self._apply_output_gate(x,out)
        if add:raise RuntimeError('Expected prepared TP8 shared projection')
        return orig(self,prepared_input,milestones,defer_output_wait,submitted_gate_up,
                    early_reduce_scatter,routed_output,routed_output_is_reduced)
    S.__init__,S.forward,R.load_model=construct,run,loaded
