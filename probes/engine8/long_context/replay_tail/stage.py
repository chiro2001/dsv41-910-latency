"""七行压缩回放的输入约束及专用缓冲，主机规划与全量 KV 发布仍由原生执行。"""
from copy import copy
from contextlib import contextmanager

TARGET=(131072,2)
CAP=65*2048
MOVING=("ori_topk_length",)
# 仅处理真实 20–39 层。C1 不使用 C2 压缩状态。
META=('query_start_loc','seq_lens','positions','slot_mapping','flat_slot_mapping','cache_seq_lens',
      'cmp_residual','block_table','ori_sparse_indices','ori_topk_length','replay_seq_lens',
      'replay_block_table','replay_cache_blocks','replay_cache_offsets','smla_metadata','qli_metadata')
HOST=('cache_kind','compress_ratio','storage_block_size','num_actual_tokens','num_input_tokens',
      'num_reqs','num_actual_reqs','num_prefills','num_decodes','num_prefill_tokens','num_decode_tokens',
      'max_query_len','ori_mask_mode','ori_win_left','ori_win_right','causal','attn_state')


def require(ok,why):
    if not ok:raise RuntimeError(why)


def spec(x):
    return (x.device,x.dtype,tuple(x.shape),tuple(x.stride()))


def key(x):
    return None if x is None else (*spec(x),x.data_ptr())


def topology(model):
    require(model.decoder_replay_start==20 and model.end_layer==40 and
            not model.use_sequence_parallel,'尾段模型形态')
    sources=[]
    prefixes={}
    for i in range(20,40):
        attn=model.layers[i].self_attn
        impl=attn.v41_impl
        role=impl.role
        require(role.layer_idx==i and role.compress_ratio==1 and
                role.is_kv_source==(i==20) and not getattr(attn,'uses_a5_packed_cache',False),
                '非 20 层 C1 尾段')
        prefixes.setdefault(impl.swa_prefix,set()).add(attn.rotary_emb.layername)
        prefixes.setdefault(impl.long_kv_source_prefix,set())
        if role.is_index_source:
            sources.append((i,role.is_candidate_source,role.uses_candidate_filter))
            prefixes.setdefault(impl.index_k_source_prefix,set())
    require(sources==[(20,True,False)]+[(i,False,True) for i in (24,28,32,36)],'索引拓扑')
    return {k:tuple(sorted(v)) for k,v in prefixes.items()}


class Slots:
    """同一底层视图仅复制一次，拒绝别名、形状、步长和稳定输入地址的变化。"""
    def __init__(self,moving=()):
        self.moving=set(moving)
        self.items={}
        self.initial=True
        self.bytes=0
        self.copied=0
        self.frames=0
        self.before()

    def before(self):
        self.alias={}
        self.seen=set()

    def bind(self,name,x,move=False):
        require(name not in self.seen,'重复输入')
        self.seen.add(name)
        addr=key(x)
        parent=self.alias.setdefault(addr,name) if addr is not None else name
        shape=None if x is None else spec(x)
        if self.initial:
            transfer=(x is not None and (move or name[-1] in self.moving))
            if parent==name:
                if transfer:
                    target=x.detach().clone()
                    self.bytes+=x.numel()*x.element_size()
                    self.copied+=1
                    require(self.bytes<=16<<20 and spec(target)==shape,'暂存预算或步长变化')
                else:
                    target=x
            else:
                target=self.items[parent][3]
            self.items[name]=(shape,parent,transfer,target)
        else:
            layout,expected,transfer,target=self.items[name]
            require(shape==layout and parent==expected,'形状或别名变化 '+str(name[-1]))
            if parent==name:
                if transfer:target.copy_(x)
                else:require(addr==key(target),'固定地址变化 '+str(name[-1]))
        return target

    def finish(self):
        require(self.seen==self.items.keys(),'少传输入')
        self.initial=False
        self.frames+=1


class Inputs:
    def __init__(self,model,moving=()):
        self.model=model
        self.names=topology(model)
        self.index_names={model.layers[i].self_attn.v41_impl.index_k_source_prefix
                          for i in (24,28,32,36)} if model is not None else set()
        self.slots=Slots(moving)
        self.markers={}
        self.cursor=None

    def update(self,ctx,args,*,fixed):
        x=ctx.additional_kwargs
        require(getattr(ctx.cudagraph_runtime_mode,'name',None)=='NONE' and
                getattr(x.get('moe_comm_type'),'name',None)=='MC2' and
                (x['num_tokens'],x['padded_num_tokens'])==(7,8) and
                len(x['mc2_mask'])==8 and len(ctx.is_padding)==7,'MC2 上下文')
        if self.slots.initial:
            self.cursor=ctx.moe_layer_index
        require(ctx.moe_layer_index==self.cursor,'MoE 游标变化')
        self.slots.before()
        bind=self.slots.bind
        bind(('context','mask'),x['mc2_mask'])
        bind(('context','padding'),ctx.is_padding)
        require(len(args) in (4,5) and all(v is None or len(v)==7 for v in args),'压缩输入')
        states=tuple(bind(('input',j),v,True) for j,v in enumerate(args))
        md=ctx.attn_metadata.copy()
        shared={}
        for name,layers in self.names.items():
            prev=md[name]
            if id(prev) in shared:
                md[name]=shared[id(prev)]
            else:
                updated=copy(prev)
                shared[id(prev)]=updated
                md[name]=updated
                host=tuple(getattr(prev,k,None) for k in HOST)
                require(self.markers.setdefault(name,host)==host,'主机参数漂移')
                require(prev.num_actual_tokens==7 and prev.num_reqs==2 and
                        prev.global_metadata is None and 0<prev.max_cache_seq_len<=CAP,'C1 尾段范围')
                for k in META:
                    setattr(updated,k,bind((name,k),getattr(prev,k,None)))
                if layers:
                    for k in ('cos','sin'):
                        setattr(updated,k,{})
            if fixed and name in self.index_names:
                md[name].max_cache_seq_len=CAP
            for layer in layers:
                for k in ('cos','sin'):
                    buf=getattr(prev,k)[layer]
                    getattr(md[name],k)[layer]=bind((name,layer,k),buf,True)
        self.slots.finish()
        return states,md

    @contextmanager
    def staged(self,ctx,args,*,fixed):
        states,md=self.update(ctx,args,fixed=fixed)
        saved=ctx.attn_metadata
        ctx.attn_metadata=md
        try:
            yield states
        finally:
            ctx.attn_metadata=saved
