"""首 20 层连续 2048 行 eager 预填充。仅 TP8、ALLTOALL 和完整共享输出。"""
from contextvars import ContextVar
from functools import wraps
from types import SimpleNamespace
from hashlib import sha256
from textwrap import dedent
import inspect

AG='tensor'
TP,N,D,LOCAL,LAYERS=8,2048,5120,256,20
FIELDS=('routed_owner','shared_owner','local_sum','full_sum','shared_input','routed_input','nonfinite')
MODES=('control','check','on')
BUCKETS={(1,0,2048,0):0,(1,1,2042,6):1}
# 只有这些版本能保证 routed 的局部行在 finalize 和 _forward_impl 的返回之间
# 不再被消费，并且没有隐式的等待、变换、门控或第二次求和。
METHODS=(
    'runner.forward',
    'runner._maybe_fused_muls_add',
    'runner._combine_shared_and_routed_output',
    'runner._maybe_reduce_shared_expert_output',
    'runner._maybe_reduce_routed_output_before_transform',
    'runner._maybe_reduce_final_output',
    'runner._forward_impl',
    'routed.forward_impl',
    'routed._forward_with_preselected_comm',
    'pf.finalize',
    'shared.forward',
)
PINS={}


def configure(reviewed):
    """调用端在各进程加载后、首次 arm 之前传入已审计基线的函数摘要。"""
    need(set(reviewed)==set(METHODS),'未覆盖所有受检查方法')
    need(all(type(v) is str and len(v)==64 and all(c in '0123456789abcdef' for c in v)
             for v in reviewed.values()),'基线摘要格式错误')
    need(not PINS or PINS==reviewed,'同一进程不能改用另一组入口')
    PINS.update(reviewed)


def need(ok,msg):
    if not ok:
        raise RuntimeError(msg)


def pin(classes):
    need(set(PINS)==set(METHODS),"未配置已审计的入口")
    for key,expected in PINS.items():
        kind,name=key.split('.')
        fn=getattr(getattr(classes,kind),name)
        raw=dedent(inspect.getsource(fn)).strip()
        need(not hasattr(fn,'__wrapped__') and sha256(raw.encode()).hexdigest()==expected,
             '发行版或挂载入口不符 '+key)


def trial(case,mode,length,batch):
    need(type(case) is int and case>0 and mode in MODES and type(length) is int and length in (8192,131072)
         and type(batch) is int and batch in (1,2),'请求参数错误')
    return case,mode,length,batch


def bucket(ctx,eager,layer):
    if ctx.cudagraph_runtime_mode!=eager or layer.use_sequence_parallel:
        return None
    extra=getattr(ctx,'additional_kwargs',{}) or {}
    for key in ('capturing','is_draft_model','is_draft_model_prefill','in_profile_run'):
        if extra.get(key) or getattr(ctx,key,False):
            return None
    md=ctx.attn_metadata
    s=md.get(layer.self_attn.v41_impl.swa_prefix) if isinstance(md,dict) else None
    if s is None or not (s.causal is True and s.num_actual_reqs==s.num_reqs==s.num_decodes+1
                         and s.num_actual_tokens==s.num_input_tokens==N
                         and s.global_metadata is None and s.dcp_read_layout is None):
        return None
    return BUCKETS.get((s.num_prefills,s.num_decodes,s.num_prefill_tokens,s.num_decode_tokens))


def address(t,x,n,device):
    need(x.shape==(n,D) and x.dtype==t.bfloat16 and x.device==device
         and x.is_contiguous() and tuple(x.stride())==(D,1),'FFN 张量布局发生变化')
    p=x.data_ptr()
    need(p>0,'空缓冲')
    return p


def separate(p,n,q,m):
    need(p+2*n*D<=q or q+2*m*D<=p,'共享、路由或合并输出存在缓冲别名')


def mismatch(t,x,y):
    need(x.shape==y.shape and x.dtype==y.dtype==t.bfloat16 and x.device==y.device,'比对布局不符')
    return (x.view(t.int16)!=y.view(t.int16)).sum(dtype=t.int32)


def candidate(t,group,mix,runner,shared,local):
    """check 和 on 同一个实现。只对原始局部行执行一次原生缩放和合并。"""
    device=shared.device
    ps=address(t,shared,N,device)
    pr=address(t,local,LOCAL,device)
    separate(ps,N,pr,LOCAL)
    reduced=t.empty_like(local)
    t.distributed.reduce_scatter_tensor(reduced,shared,op=t.distributed.ReduceOp.SUM,group=group)
    merged=mix(runner,reduced,local,defer_add_input=None)
    pm=address(t,merged,LOCAL,device)
    separate(pm,LOCAL,pr,LOCAL)
    separate(pm,LOCAL,reduced.data_ptr(),LOCAL)
    out=t.empty((N,D),dtype=shared.dtype,device=device)
    if AG=='tensor':
        t.distributed.all_gather_into_tensor(out,merged,group=group)
    else:
        t.distributed.all_gather(list(t.tensor_split(out,TP,dim=0)),merged,group)
    return out,reduced,merged


def identity(c,tp,rank,layer,r):
    m=layer.mlp
    sh=r.ascend_shared_experts
    ro=r.routed_experts
    need(type(m) is c.model and type(r) is c.runner and type(sh) is c.shared and type(ro) is c.routed
         and m.experts is r and m.layer_idx==layer.layer_idx and m.tp_rank==rank and m.tp_size==TP
         and not m.is_sequence_parallel and not r.moe_config.is_sequence_parallel
         and r.moe_config.tp_group is tp and sh.moe_config.tp_group is tp and sh.layer is m.shared_experts
         and sh.parallel_mode().name=='TENSOR_PARALLEL' and not sh.multistream_overlap
         and r._plain_tail_add and not r._explicit_muls_add and r.routed_scaling_factor==1.0
         and r.is_internal_router and r.routed_input_transform is None and r.routed_output_transform is None
         and not r._megamoe_shared_expert_fused and not r._shared_gate_add_enabled
         and not r._should_reduce_routed_before_combine() and r._needs_final_output_reduction()
         and ro.return_with_event and getattr(ro,'_ascend_moe_lora_context',None) is None
         and tp.device_communicator is not None and getattr(tp.device_communicator,'quantized_ar',None) is None,
         '非目标 shared TP、通信组、门控、变换、缩放或融合')
    return (id(layer),id(m),id(r),id(ro),id(sh),id(m.shared_experts),id(tp.device_group),id(tp.device_communicator))


class Controller:
    def __init__(self,t,tp,ep,rank,classes,context,eager):
        c=classes
        self.t,self.tp,self.ep,self.rank=t,tp,ep,rank
        self.scope=ContextVar('ffn_scatter_scope',default=None)
        self.active,self.ready,self.generation=None,{},0
        need(AG in ('tensor','list') and all(g.world_size==TP and g.rank_in_group==rank for g in (tp,ep))
             and 0<=rank<TP,'需要同序 TP8、EP8')
        for group in (tp.device_group,tp.cpu_group,ep.device_group):
            need(t.distributed.get_world_size(group)==TP and t.distributed.get_rank(group)==rank,'组规模或顺序变化')
        need(callable(getattr(t.distributed,'reduce_scatter_tensor',None)) and
             (AG=='list' or callable(getattr(t.distributed,'all_gather_into_tensor',None))),'通信 API 不可用')
        pin(c)
        original=c.layer._forward_ffn
        finalize=c.pf.finalize
        impl=c.runner._forward_impl
        gate=c.runner._maybe_reduce_shared_expert_output
        mix=c.runner._maybe_fused_muls_add
        self.mix=mix

        @wraps(original)
        def track(layer,x,*args,**kw):
            if (self.active is None or type(layer) is not c.layer or not 0<=layer.layer_idx<LAYERS
                    or x.shape!=(N,D) or t.npu.is_current_stream_capturing()):
                return original(layer,x,*args,**kw)
            ctx=context()
            b=bucket(ctx,eager,layer)
            if b is None:
                return original(layer,x,*args,**kw)
            case,mode,length,batch=self.active
            layer_id=layer.layer_idx
            step,index=divmod(self.calls,LAYERS)
            need(index==layer_id and step//(length//N)==b<batch and self.scope.get() is None,
                 '完整块类型、层序、数量或重入异常')
            r=layer.mlp.experts
            need(x.device.type=='npu' and ctx.no_compile_layers[r.layer_name] is r,'目标实例或设备不一致')
            key=identity(c,tp,rank,layer,r)
            f=SimpleNamespace(mode=mode,phase='enter',runner=r,index=index,ordinal=self.calls,bucket=b,
                              key=key,device=x.device,stream=t.npu.current_stream())
            token=self.scope.set(f)
            try:
                result=original(layer,x,*args,**kw)
                need(f.phase=='done' and address(t,result[1],N,f.device)==f.output
                     and f.stream==t.npu.current_stream(),'原生合并返回路径、布局或流异常')
                if mode=='check':
                    self.check_result(f,result[1])
                    self.sequence.append(f.key)
                self.cover[b][index]+=1
                self.calls+=1
                return result
            finally:
                self.scope.reset(token)
                vars(f).clear()

        @wraps(finalize)
        def collect(pf,hidden_states,reduce_results,padded_hidden_states_shape=None):
            f=self.scope.get()
            if f is None:
                return finalize(pf,hidden_states,reduce_results,padded_hidden_states_shape)
            need(f.phase=='impl' and type(pf) is c.pf and pf.tp_size==TP and pf.tp_rank==rank
                 and pf.moe_config.tp_group is tp and pf.num_tokens==N and not pf.replace_allreduce
                 and pf.lora_context is None and not reduce_results and padded_hidden_states_shape==(N,D)
                 and not t.npu.is_current_stream_capturing() and f.stream==t.npu.current_stream(),
                 '仅支持真实 ALLTOALL 等长 TP8 分片')
            p=address(t,hidden_states,LOCAL,f.device)
            separate(p,LOCAL,f.input,N)
            f.phase='routed'
            f.key=(*f.key,id(pf),f.bucket)
            if f.mode=='on':
                need(f.key==self.expected[f.ordinal],'已验证的实例或分片发生变化')
                f.local=hidden_states
                # 仅在 _forward_impl 内借用。其返回包装器保证返回完整的两份张量。
                return hidden_states
            if f.mode=='check':
                f.local=hidden_states
            full=finalize(pf,hidden_states,reduce_results,padded_hidden_states_shape)
            f.routed=address(t,full,N,f.device)
            separate(f.routed,N,p,LOCAL)
            if f.mode=='check':
                f.full=full
            self.native_gather+=1
            return full

        @wraps(impl)
        def inside(r,*a,**k):
            f=self.scope.get()
            if f is None:
                return impl(r,*a,**k)
            need(f.phase=='enter' and r is f.runner and k.get('prequantized_mx') is None,
                 '原生 runner 调用重入或进入其他路径')
            hidden=a[0] if a else k['hidden_states']
            f.input=address(t,hidden,N,f.device)
            f.phase='impl'
            shared,routed=impl(r,*a,**k)
            need(f.phase=='routed' and f.stream==t.npu.current_stream(),'未看到本层分片或共享输出尚未就绪')
            f.shared=address(t,shared,N,f.device)
            separate(f.shared,N,f.input,N)
            f.phase='pair'
            if f.mode=='on':
                need(routed is f.local,'原路由局部结果被改变')
                out,_,_=candidate(t,tp.device_group,mix,r,shared,f.local)
                f.routed=address(t,out,N,f.device)
                self.candidates+=1
                del f.local
                separate(f.routed,N,f.shared,N)
                # 不允许 256 行结果穿过 moe_forward_shared 的全形状接口。
                return shared,out
            need(address(t,routed,N,f.device)==f.routed,'路由收集后被改写')
            separate(f.routed,N,f.shared,N)
            return shared,routed

        @wraps(gate)
        def shared_gate(r,shared_output,fused_output_is_reduced=None):
            f=self.scope.get()
            if f is None:
                return gate(r,shared_output,fused_output_is_reduced)
            need(f.phase=='pair' and r is f.runner and fused_output_is_reduced is True
                 and address(t,shared_output,N,f.device)==f.shared,'共享规约输入或已规约标记改变')
            f.phase='gate'
            if f.mode=='on':
                return shared_output
            if f.mode=='check':
                f.raw=shared_output.clone()
            result=gate(r,shared_output,fused_output_is_reduced)
            need(result.data_ptr()==f.shared,'共享 TP SUM 不再原地写回')
            if f.mode=='check':
                f.reduced=result
            self.native_sum+=1
            return result

        @wraps(mix)
        def combine(r,shared_output,fused_output,*,defer_add_input=None):
            f=self.scope.get()
            if f is None:
                return mix(r,shared_output,fused_output,defer_add_input=defer_add_input)
            need(f.phase=='gate' and r is f.runner and shared_output.data_ptr()==f.shared
                 and fused_output.data_ptr()==f.routed and defer_add_input is None,'合并参数或延后标记不符')
            if f.mode=='on':
                out=fused_output
            else:
                out=mix(r,shared_output,fused_output,defer_add_input=None)
                separate(out.data_ptr(),N,f.routed,N)
                self.native_mix+=1
            f.output=address(t,out,N,f.device)
            separate(f.output,N,f.shared,N)
            f.phase='done'
            return out

        self.bindings=[(c.layer,'_forward_ffn',track),(c.pf,'finalize',collect),
                       (c.runner,'_forward_impl',inside),(c.runner,'_maybe_reduce_shared_expert_output',shared_gate),
                       (c.runner,'_maybe_fused_muls_add',combine)]
        for cls,key,fn in self.bindings:
            setattr(cls,key,fn)

    def vote(self,value):
        peers=[None]*TP
        with self.t.inference_mode(False):
            self.t.distributed.all_gather_object(peers,value,group=self.tp.cpu_group)
        return peers

    def check_result(self,f,native):
        t=self.t
        tag=(self.generation,self.active[0],f.ordinal,f.index,f.bucket,AG)
        need(all(v==tag for v in self.vote(tag)),'八路候选通信位置不一致')
        local=f.local
        lo=self.rank*LOCAL
        region=slice(lo,lo+LOCAL)
        saved=f.raw.clone()
        local_saved=local.clone()
        out,sh,y=candidate(t,self.tp.device_group,self.mix,f.runner,f.raw,local)
        self.candidates+=1
        metrics=(mismatch(t,local,f.full[region]),mismatch(t,sh,f.reduced[region]),
                 mismatch(t,y,native[region]),mismatch(t,out,native),mismatch(t,saved,f.raw),
                 mismatch(t,local_saved,local),(~t.isfinite(out)).sum(dtype=t.int32))
        self.diffs[f.ordinal].copy_(t.stack(metrics))

    def arm(self,spec):
        need(self.active is None and self.scope.get() is None
             and all(getattr(c,k) is v for c,k,v in self.bindings),'上一请求未收尾或入口已被替换')
        case,mode,length,batch=spec
        shape=length,batch
        self.generation+=1
        self.calls=self.native_gather=self.native_sum=self.native_mix=self.candidates=0
        self.cover=[[0]*LAYERS for _ in range(2)]
        self.expected,self.proof=(),None
        count=length//N*batch*LAYERS
        if mode=='check':
            self.ready.pop(shape,None)
            self.sequence=[]
            self.diffs=self.t.full((count,len(FIELDS)),-1,dtype=self.t.int32,device='npu')
        elif mode=='on':
            need(shape in self.ready,'缺少同实例同形状八路校验')
            self.proof,self.expected=self.ready[shape]
            need(len(self.expected)==count and 0<self.proof[0]<case,'前置校验代次或调用数不符')
        tag=(spec,self.generation,self.proof,AG)
        need(all(v==tag for v in self.vote(tag)),'八路请求、执行模式或前置证据不一致')
        self.active=spec
        return self.report()

    def report(self):
        case,mode,length,batch=self.active
        return dict(rank=self.rank,generation=self.generation,case=case,mode=mode,length=length,batch=batch,
                    calls=self.calls,cover=[r.copy() for r in self.cover],gather=AG,proof=self.proof,
                    native=[self.native_gather,self.native_sum,self.native_mix],candidates=self.candidates)

    def seal(self,case):
        need(self.active is not None and self.active[0]==case and self.scope.get() is None,'无效收尾')
        result=self.report()
        if self.active[1]=='check':
            counts=self.diffs.cpu().tolist()
            del self.diffs
            result['diff']={k:sum(row[i] for row in counts) for i,k in enumerate(FIELDS)}
            result['first']=next((i for i,row in enumerate(counts) if any(row)),None)
            reports=self.vote(result)
            try:
                validate(reports,*self.active)
            except RuntimeError:
                self.ready.pop(self.active[2:],None)
            else:
                self.ready[self.active[2:]]=([case,self.generation,*self.active[2:]],tuple(self.sequence))
            del self.sequence
        self.active=None
        self.expected=()
        return result


def arm(worker,case,mode,length,batch=1):
    spec=trial(case,mode,length,batch)
    if not hasattr(worker,'_scatter_live'):
        import torch
        from vllm.distributed import get_tp_group
        from vllm.distributed.parallel_state import get_ep_group
        from vllm_ascend.attention.dsa_v41 import get_forward_context,CUDAGraphMode
        from vllm_ascend.models.deepseek_v41.model import DeepseekV41DecoderLayer,DeepseekV41MoE
        from vllm_ascend.ops.fused_moe.prepare_finalize import PrepareAndFinalizeWithAll2All
        from vllm_ascend.ops.fused_moe.fused_moe import AscendMoERunner
        from vllm_ascend.ops.fused_moe.routed_experts import AscendRoutedExperts
        from vllm_ascend.ops.fused_moe.shared_experts import AscendSharedExperts
        cfg=getattr(worker.model_runner,'vllm_config',None) or worker.vllm_config
        p=cfg.parallel_config
        need(p.tensor_parallel_size==TP and p.pipeline_parallel_size==p.data_parallel_size==1
             and p.prefill_context_parallel_size==p.decode_context_parallel_size==1
             and cfg.load_config.load_format=='safetensors' and cfg.scheduler_config.max_num_batched_tokens==N,
             '需要 TP8、原生权重与 2048 调度')
        types=SimpleNamespace(layer=DeepseekV41DecoderLayer,model=DeepseekV41MoE,runner=AscendMoERunner,
                  routed=AscendRoutedExperts,shared=AscendSharedExperts,pf=PrepareAndFinalizeWithAll2All)
        worker._scatter_live=Controller(torch,get_tp_group(),get_ep_group(),int(worker.rank),types,
                                        get_forward_context,CUDAGraphMode.NONE)
    return worker._scatter_live.arm(spec)


def seal(worker,case):
    return worker._scatter_live.seal(case)


def validate(reports,case,mode,length,batch=1):
    spec=trial(case,mode,length,batch)
    n=length//N
    total=n*batch*LAYERS
    need(sorted(r['rank'] for r in reports)==list(range(TP)) and
         len({r['generation'] for r in reports})==1 and reports[0]['generation']>0,'八路或代次不一致')
    for r in reports:
        need(tuple(r[k] for k in ('case','mode','length','batch'))==spec and r['gather']==AG
             and r['calls']==total and r['cover']==[[n]*LAYERS,[n if batch==2 else 0]*LAYERS]
             and r['native']==[0 if mode=='on' else total]*3 and r['candidates']==(0 if mode=='control' else total),
             '请求、层、预算或实际通信覆盖异常')
        if mode=='check':
            need(r['first'] is None and r['diff']==dict.fromkeys(FIELDS,0),
                 f"路 {r['rank']} 首次差异 {r['first']} 计数 {r['diff']}")
        else:
            need('first' not in r and 'diff' not in r,'非核验臂出现额外诊断')
        if mode=='on':
            p=r['proof']
            need(isinstance(p,list) and len(p)==4 and p[2:]==[length,batch] and p==reports[0]['proof']
                 and 0<p[0]<case and 0<p[1]<r['generation'],'缺少同形状前置证据')
        else:
            need(r['proof'] is None,'错误引用核验记录')
    return True
