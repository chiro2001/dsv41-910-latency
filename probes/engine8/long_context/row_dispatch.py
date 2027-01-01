"""全量激活量化与行号 A2AV。多实现共享单一挂钩，独立校验，动态逐层选行。"""
from collections import Counter
from contextvars import ContextVar
from copy import copy
from functools import wraps

TP, LOCAL, K, EXPERTS, D, LAYERS, C = 8, 256, 6, 48, 5120, 20, 16
N = TP * LOCAL
S = LOCAL * K
MODES = ('control', 'check', 'on')
VARIANTS = ('overlap', 'serial', 'selected')
FIELDS = ('full_hidden', 'local_hidden', 'topk_ids', 'topk_weights', 'input_splits',
          'output_splits', 'sender_permutation', 'sender_bf16', 'group_list', 'labels',
          'raw_int8', 'raw_scale', 'post_int8', 'post_scale', 'receiver_permutation')


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def trial(case, mode, length, batch):
    require(type(case) is int and case > 0 and mode in MODES, '未知行号派发模式')
    require(type(length) is int and 0 < length <= 524288 and length % N == 0
            and type(batch) is int and batch == 1, '仅支持 B1 2048 整块')
    return case, mode, length, batch


def codes(rank):
    # BF16 精确表示 0..255 和 0..7，收包后再用整数合成全局行号。
    return [[i, rank] + [0]*(C-2) for i in range(LOCAL)]


def marker_rows(array, counts):
    import numpy as np
    require(len(counts) == TP and min(counts) >= 0 and array.shape == (sum(counts), C), '行号包长度错误')
    local, sources = array[:, 0], array[:, 1]
    require(not np.any(array[:, 2:]) and np.all((0 <= local) & (local < LOCAL))
            and np.all(local == np.floor(local))
            and np.array_equal(sources, np.repeat(np.arange(TP), counts)), '行号包内容或源路拼接顺序错误')
    return local.astype(np.int64) + LOCAL * sources.astype(np.int64)


def permutations(mapping, size):
    import numpy as np
    p = np.asarray(mapping).reshape(-1)
    require(p.dtype.kind == 'i' and p.size == size and np.array_equal(np.sort(p),np.arange(size)), '索引非双射')
    return (('direct', p), ('inverse', np.argsort(p)))


def sender_layout(ids, mapping, rows, splits):
    """不假定等专家项的内部次序。用真实路由、示踪行和原生索引反推编码。"""
    import numpy as np
    require(ids.shape == (LOCAL,K) and ids.dtype.kind == 'i' and ids.min() >= 0 and ids.max() < EXPERTS*TP,
            '源路由形状或范围异常')
    expected = np.sort(ids.reshape(-1))
    require(np.array_equal(np.bincount(expected//EXPERTS, minlength=TP), splits), '源路由分割不同')
    options = []
    for name, index in permutations(mapping,S):
        for axis, r, j in (('row', index//K, index%K), ('slot', index%LOCAL, index//LOCAL)):
            if np.array_equal(rows,r) and np.array_equal(expected,ids[r,j]):
                options.append(name+'_'+axis)
    # 若内核采用其他编码，继续比对原始张量与两级映射，最终由 validate 拒绝未知契约。
    return options


def receiver_layout(labels, mapping, counts, outputs):
    import numpy as np
    v = np.asarray(labels).reshape(-1)
    require(v.size == sum(outputs) and np.all((v>=0) & (v<EXPERTS))
            and np.array_equal(np.bincount(v,minlength=EXPERTS),np.asarray(counts).reshape(-1)), '接收端计数不同')
    cursor = 0
    for n in outputs:
        chunk = v[cursor:cursor+n]
        require(np.all(chunk[:-1] <= chunk[1:]), '同源标签次序异常')
        cursor += n
    options = [name for name, index in permutations(mapping,v.size) if np.array_equal(v[index],np.sort(v))]
    return options


def pure(ctx, eager_mode, layer):
    if ctx.cudagraph_runtime_mode != eager_mode or layer.use_sequence_parallel or ctx.attn_metadata is None:
        return False
    extra = getattr(ctx,'additional_kwargs',{}) or {}
    for name in ('capturing', 'in_profile_run', 'is_draft_model', 'is_draft_model_prefill'):
        if extra.get(name) or getattr(ctx,name,False):
            return False
    s = ctx.attn_metadata[layer.self_attn.v41_impl.swa_prefix]
    return (s.causal is True and s.num_actual_reqs == s.num_reqs == s.num_prefills == 1
            and s.num_decode_tokens == s.num_decodes == 0
            and s.num_actual_tokens == s.num_input_tokens == s.num_prefill_tokens == s.max_query_len == N
            and s.global_metadata is None and s.dcp_read_layout is None)


def contract(t, frame, d, data, rank, ep):
    pf, full = frame['prepare']
    x, ids, w = data.hidden_states, data.topk_ids, data.topk_weights
    require(not pf.replace_allreduce and pf.tp_size == TP and pf.tp_rank == rank
            and pf.num_tokens == N and pf.lora_context is None and d.lora_context is None, '非标准 TP 切片')
    require(d.ep_group is ep.device_group and d.ep_size == TP and d.ep_rank == rank
            and d.top_k == K and d.num_local_experts == EXPERTS and d.num_experts == EXPERTS*TP
            and d.local_expert_indices == list(range(rank*EXPERTS,(rank+1)*EXPERTS)), 'EP 分区不同')
    require(x.device.type == 'npu' and full.shape == (N,D) and x.shape == (LOCAL,D)
            and x.dtype == full.dtype == t.bfloat16 and x.is_contiguous() and full.is_contiguous()
            and ids.shape == w.shape == (LOCAL,K) and ids.dtype in (t.int32,t.int64)
            and full.device == x.device == ids.device == w.device, '输入契约不同')
    require(data.quant.dispatch_with_quant and not data.quant.is_mxfp, '未启用标准派发量化')
    # 只记录对象、布局与执行分支。每次均重新取真实分割、TopK 及映射。
    return (frame['layer'],frame['owner'],id(d),id(pf),x.device,ids.dtype,w.dtype,data.quant.get_dst_type)


def native_contract(t, frame, data, result):
    raw, scale, labels, quant, dst = frame['post']
    meta = result.combine_metadata
    require(quant and dst == data.quant.get_dst_type and raw.dtype == t.int8
            and scale.dtype == t.float32 and raw.shape == (labels.numel(),D)
            and scale.numel() == labels.numel() and labels.dtype == t.int32, '未命中 INT8 量化派发')
    require(frame['pre'][0].shape == (S,D) and frame['pre'][0].dtype == t.bfloat16, '未获得量化前置换')
    require(result.group_list_type == 1 and meta.hidden_shape == meta.hidden_shape_before_permute == data.hidden_states.shape
            and meta.topk_weights is data.topk_weights, '原生合并输入来源不同')


def compare(t, x, y):
    require(x.shape == y.shape and x.dtype == y.dtype and x.device == y.device,
            f'比对契约变化 {x.shape} {x.dtype} / {y.shape} {y.dtype}')
    # 逐元素核对原始位型，保留有符号零和 NaN 的差异。
    kind = {t.float32:t.int32,t.bfloat16:t.int16,t.float16:t.int16}.get(x.dtype,x.dtype)
    a, b = x.contiguous().view(kind), y.contiguous().view(kind)
    return (a != b).sum(dtype=t.int32)


def host(x):
    return x.detach().cpu().numpy()


def rows(t, payload):
    # 只在转成整数后做乘加。行号由整数可精确表示的固定输入经置换产生。
    return (payload[:,0].to(t.int32) + payload[:,1].to(t.int32)*LOCAL).to(t.int64)


def fresh(d):
    q = copy(d)
    # 保持原层的锁页缓冲、就绪事件和分割表不被二次预处理覆盖。
    q._input_splits_staging = q._output_splits_staging = q._splits_copy_done = None
    return q


def full_quant(t, mod, full, dst, mxfp):
    x, scale = mod.DeviceOperator.npu_dynamic_quant(full,act_quant_type=dst,use_mxfp_quant=mxfp)
    require(x.dtype == t.int8 and x.shape == (N,D) and scale.dtype == t.float32
            and scale.shape[0] == N and scale.numel() == N and x.device == scale.device == full.device,
            '整块量化形状、类型或设备不同')
    return x,scale


def candidate(ctl, frame, d, data, audit=None):
    """只用当前层真实路由。每个源路发送全部 1536 个槽，保留重复行。"""
    t, mod = ctl.t, ctl.mod
    full = frame['prepare'][1]
    original_shape = data.hidden_states.shape
    # 准入限定二维 256x5120，等于原生 view(-1, hidden.size(-1)) 的形状。
    if d not in ctl.shadows:
        ctl.shadows[d] = fresh(d)
    shadow = ctl.shadows[d]
    payload, inv, groups, ins, outs, tags, _, _ = ctl.pre(shadow,ctl.marker,data.topk_ids)
    require(payload.shape == (S,C) and payload.dtype == t.bfloat16 and payload.is_contiguous()
            and inv.numel() == S and groups.numel() == EXPERTS, '首轮置换契约变化')
    if audit is not None:
        ctl.check_splits(ins,outs,audit)
    # 保持连续发送区和 handle 有效，直到原生通信完成。不能 resize 图区或复用原始激活。
    dst, mxfp = data.quant.get_dst_type, data.quant.is_mxfp
    variant = ctl.variant
    send, incoming, handle = mod.async_all_to_all(payload,outs,ins,d.ep_group)
    # 量化仅依赖已完成的完整激活。沿用当前计算流，不在等候前读取任何收包字段。
    try:
        if variant == 'overlap':
            full_x, full_scale = full_quant(t,mod,full,dst,mxfp)
    finally:
        handle.wait()
    if variant == 'serial':
        full_x, full_scale = full_quant(t,mod,full,dst,mxfp)
    m = incoming.shape[0]
    require(m > 0 and incoming.shape == (m,C) and incoming.dtype == t.bfloat16
            and tags.numel() == m and tags.dtype == t.int32, '接收行号或标签布局不同')
    if audit is not None:
        sent = [0]*TP
        sent[ctl.rank] = S
        src = marker_rows(payload.detach().cpu().float().numpy(),sent) - ctl.rank*LOCAL
        marker_rows(incoming.detach().cpu().float().numpy(),outs)
        audit.update(payload=payload,src=src,tags=tags)
    # 同一组整数行号选激活和尺度。保留重复槽、源路次序及尺度的原始尾维。
    indices = rows(t,incoming)
    if variant == 'selected':
        selected = full.index_select(0,indices)
        x, scale = mod.DeviceOperator.npu_dynamic_quant(selected,act_quant_type=dst,use_mxfp_quant=mxfp)
    else:
        x = full_x.index_select(0,indices)
        scale = full_scale.index_select(0,indices)
    require(x.dtype == t.int8 and x.shape == (m,D) and scale.dtype == t.float32 and scale.numel() == m,
            '接收端量化契约变化')
    if audit is not None:
        audit.update(raw=x,scale=scale)
    out, new_scale, rev = ctl.post(shadow,x,scale,tags,True,dst)
    require(out.shape == (m,D) and out.dtype == t.int8 and new_scale.numel() == m
            and new_scale.dtype == t.float32 and rev.numel() == m, '二次置换契约变化')
    # 两份分割表均由原生预处理复制，独立于下一层的锁页暂存区。逆置换使用原始激活形状。
    meta = mod.MoEAllToAllCombineMetadata(
        input_splits=ins,output_splits=outs,topk_weights=data.topk_weights,
        reversed_local_input_permutation_mapping=inv,reversed_global_input_permutation_mapping=rev,
        hidden_shape=original_shape,hidden_shape_before_permute=original_shape)
    return mod.MoETokenDispatchOutput(hidden_states=out,dynamic_scale=new_scale,group_list=groups,
                                     group_list_type=1,combine_metadata=meta)


def inspect_pair(ctl,frame,d,data,native,other,audit):
    t,rank = ctl.t,ctl.rank
    full = frame['prepare'][1]
    raw,scale,labels,_,_ = frame['post']
    real,alt = native.combine_metadata,other.combine_metadata
    require(native.group_list_type == other.group_list_type == 1 and real.topk_weights is alt.topk_weights
            and real.hidden_shape == alt.hidden_shape and real.hidden_shape_before_permute == alt.hidden_shape_before_permute,
            '合并形状或概率对象不同')
    ins,outs = alt.input_splits,alt.output_splits
    inv,rev = alt.reversed_local_input_permutation_mapping,alt.reversed_global_input_permutation_mapping
    truth = t.empty_like(full)
    t.distributed.all_gather(list(t.tensor_split(truth,TP,dim=0)),data.hidden_states,group=d.ep_group)
    checks = {}
    def add(key,a,b):
        checks[key] = compare(t,a,b)
    add('full_hidden',full,truth)
    add('local_hidden',full[rank*LOCAL:(rank+1)*LOCAL],data.hidden_states)
    del truth
    sender = sender_layout(host(data.topk_ids),host(real.reversed_local_input_permutation_mapping),audit['src'],ins)
    receiver = receiver_layout(host(labels),host(real.reversed_global_input_permutation_mapping),
                               host(native.group_list),outs)
    add('sender_permutation',inv,real.reversed_local_input_permutation_mapping)
    add('sender_bf16',frame['pre'][0],full.index_select(0,rows(t,audit['payload'])))
    add('group_list',other.group_list,native.group_list)
    add('labels',audit['tags'],labels)
    add('raw_int8',audit['raw'],raw)
    add('raw_scale',audit['scale'],scale)
    add('post_int8',other.hidden_states,native.hidden_states)
    add('post_scale',other.dynamic_scale,native.dynamic_scale)
    add('receiver_permutation',rev,real.reversed_global_input_permutation_mapping)
    add('topk_ids',data.topk_ids,frame['ids'])
    add('topk_weights',alt.topk_weights,frame['weights'])
    diffs = audit['diffs']
    diffs.update(zip(checks,t.stack(list(checks.values())).cpu().tolist()))
    require(set(diffs) == set(FIELDS),'缺少比对列')
    info = dict(ids=str(data.topk_ids.dtype), sender_idx=str(inv.dtype), receiver_idx=str(rev.dtype),
                sender_shape=list(inv.shape), receiver_shape=['M' if i==int(sum(outs)) else int(i) for i in rev.shape],
                sender=sender,receiver=receiver,receive_rows=int(sum(outs)),local_rows=int(ins[rank]))
    return diffs,info


def validate_matrix(entries):
    import numpy as np
    require(len(entries)==TP and not any(x[2] for x in entries),'全组收发分割漂移')
    send = np.asarray([x[0] for x in entries])
    recv = np.asarray([x[1] for x in entries])
    require(send.shape == recv.shape == (TP,TP) and np.array_equal(send.T,recv)
            and np.all(send>=0) and np.all(send.sum(axis=1)==S) and np.all(recv.sum(axis=1)>0),
            '全组分割转置不一致或出现空目的路')


class Controller:
    def __init__(self,t,tp,ep,rank,layer_cls,pf_cls,mod,context,eager_mode):
        self.t,self.tp,self.rank,self.ep,self.mod = t,tp,rank,ep,mod
        self.active = None
        self.generation = 0
        self.shadows = {}
        self.ready = {}
        self.users = set()
        self.scope = ContextVar('balanced_route_frame',default=None)
        require(all(g.world_size == TP and g.rank_in_group == rank for g in (tp,ep)), '需要同序 TP8、EP8')
        for group in (tp.cpu_group,tp.device_group,ep.device_group):
            require(t.distributed.get_world_size(group)==TP and t.distributed.get_rank(group)==rank, '进程组顺序错误')
        cls = mod.TokenDispatcherWithAll2AllV
        ffn, prepare, dispatch = layer_cls._forward_ffn, pf_cls.prepare, cls.token_dispatch
        self.pre, self.post = cls._dispatch_preprocess, cls._dispatch_postprocess
        require(not any(hasattr(fn,'_route_ctl') or hasattr(fn,'_route_on_ctl') or hasattr(fn,'_balanced_route_ctl') for fn in (ffn,prepare,dispatch,self.pre,self.post)),'重复挂载')
        self.marker = t.tensor(codes(rank),dtype=t.bfloat16,device='npu')

        @wraps(ffn)
        def track(layer,x,*args,**kw):
            if (self.active is None or type(layer) is not layer_cls or not 0<=layer.layer_idx<LAYERS
                    or x.shape!=(N,D) or t.npu.is_current_stream_capturing() or not pure(context(),eager_mode,layer)):
                return ffn(layer,x,*args,**kw)
            require(self.scope.get() is None and layer.layer_idx==self.frames%LAYERS, '预填充重入或顺序异常')
            require(self.frames < self.active[2]//N*LAYERS, '预填充超出请求边界')
            self.frames += 1
            token = self.scope.set(dict(layer=layer.layer_idx,owner=id(layer)))
            try:
                result = ffn(layer,x,*args,**kw)
                require(self.prepares == self.calls == self.frames, '目标层未完整执行 A2AV')
                return result
            finally:
                self.scope.reset(token)

        @wraps(prepare)
        def prepare_hook(pf,hidden_states,*args,**kw):
            frame = self.scope.get()
            if frame is not None and type(pf) is pf_cls:
                require('prepare' not in frame,'同一层多次准备')
                frame['prepare'] = pf, hidden_states
                self.prepares += 1
            return prepare(pf,hidden_states,*args,**kw)

        @wraps(self.pre)
        def pre_hook(d,*args,**kw):
            out = self.pre(d,*args,**kw)
            frame = self.scope.get()
            if frame is not None and frame.get('collect') is d:
                require('pre' not in frame,'重复首轮置换')
                frame['pre'] = out
            return out

        @wraps(self.post)
        def post_hook(d,global_input_tokens,dynamic_scale_after_all2all,
                      global_input_tokens_local_experts_indices,with_quant,dst_type):
            args = (global_input_tokens,dynamic_scale_after_all2all,global_input_tokens_local_experts_indices,
                    with_quant,dst_type)
            frame = self.scope.get()
            if frame is not None and frame.get('collect') is d:
                require('post' not in frame,'重复二次置换')
                frame['post'] = args
            return self.post(d,*args)

        @wraps(dispatch)
        def invoke(d,token_dispatch_input):
            frame = self.scope.get()
            if frame is None or type(d) is not cls or t.npu.is_current_stream_capturing():
                return dispatch(d,token_dispatch_input)
            require(self.calls%LAYERS==frame['layer'] and self.calls<self.frames, '派发调用序列错误')
            self.calls += 1
            data = token_dispatch_input
            mode = self.active[1]
            if mode == 'control':
                self.native += 1
                return dispatch(d,data)
            if mode == 'on':
                key = contract(t,frame,d,data,self.rank,self.ep)
                require(key == self.expected[self.calls-1],'调用偏离本引擎已核验的层、通信组或量化类型')
                output = candidate(self,frame,d,data)
                self.replaced[frame['layer']] += 1
                return output
            # 同帧先执行未改动的原生入口。输入和原生中间结果都要活到双算结束。
            frame.update(ids=data.topk_ids.clone(),weights=data.topk_weights.clone(),collect=d)
            native = dispatch(d,data)
            self.native += 1
            del frame['collect']
            error = None
            try:
                key = contract(t,frame,d,data,self.rank,self.ep)
                native_contract(t,frame,data,native)
            except Exception as exc:
                error = exc
            ready = self.vote((self.calls,frame['layer'],error is None))
            if any(v!=(self.calls,frame['layer'],True) for v in ready):
                raise RuntimeError(f'派发前置条件不一致 {ready}') from error
            audit = dict(real=native.combine_metadata)
            other = candidate(self,frame,d,data,audit)
            diffs, info = inspect_pair(self,frame,d,data,native,other,audit)
            self.record(frame['layer'],diffs,info)
            self.sequence.append(key)
            del frame['pre'], frame['post'], frame['ids'], frame['weights']
            return native

        for owner,key,fn in ((layer_cls,'_forward_ffn',track),(pf_cls,'prepare',prepare_hook),
                             (cls,'_dispatch_preprocess',pre_hook),(cls,'_dispatch_postprocess',post_hook),
                             (cls,'token_dispatch',invoke)):
            fn._balanced_route_ctl = True
            setattr(owner,key,fn)

    def vote(self,message):
        require(self.active[1] == 'check','禁止在计时臂投票')
        peers = [None]*TP
        with self.t.inference_mode(False):
            self.t.distributed.all_gather_object(peers,message,group=self.tp.cpu_group)
        return peers

    def check_splits(self,ins,outs,audit):
        import numpy as np
        meta = audit['real']
        diffs = {}
        for key,x,y in (('input_splits',ins,meta.input_splits),('output_splits',outs,meta.output_splits)):
            require(x.shape == y.shape == (TP,) and x.dtype == y.dtype,'分割表契约不同')
            diffs[key] = int(np.count_nonzero(x != y))
        validate_matrix(self.vote((ins.tolist(),outs.tolist(),any(diffs.values()))))
        audit['diffs'] = diffs

    def arm(self,spec,variant='overlap'):
        case,mode,length,batch = spec
        require(variant in VARIANTS,'未知量化调度')
        # portfolio 在原生对照中依次启用全部组件，并以相反顺序回收。只执行一次实测。
        if mode=='control' and self.active==spec:
            require(variant not in self.users,'原生臂重复启用同一实现')
            self.users.add(variant)
            return self.report()
        require(self.active is None and not self.users,'上一请求未结束或同一臂混用了多个派发')
        self.variant = 'control' if mode=='control' else variant
        authorization = (variant,length)
        self.expected = ()
        self.proof = None
        if mode == 'on':
            require(authorization in self.ready,'尚无同一实例、同一实现、同一长度的全组逐位核验')
            self.proof,self.expected = self.ready[authorization]
            require(self.proof[0]<case and len(self.expected)==length//N*LAYERS,'前置核验代次或长度不符')
        elif mode == 'check':
            self.ready.pop(authorization,None)
            self.sequence = []
            self.widths = []
            self.local = 0
            self.diff = Counter({key:0 for key in FIELDS})
            self.layouts = self.first = self.sender = self.receiver = None
        self.t.npu.synchronize()
        self.generation += 1
        self.active = spec
        self.users.add(variant)
        self.frames = self.prepares = self.calls = self.native = 0
        self.checked = [0]*LAYERS
        self.replaced = [0]*LAYERS
        if mode == 'check':
            label = (self.generation,self.active,self.variant)
            require(all(x==label for x in self.vote(label)),'全组代次或请求不同')
        return self.report()

    def record(self,layer,diffs,info):
        self.checked[layer] += 1
        self.widths.append(info['receive_rows'])
        self.local += info['local_rows']
        layout = {key:info[key] for key in ('ids','sender_idx','receiver_idx','sender_shape','receiver_shape')}
        if self.layouts is None:
            self.layouts = layout
            self.sender = set(info['sender'])
            self.receiver = set(info['receiver'])
        require(layout==self.layouts, '层间索引契约变化')
        self.sender.intersection_update(info['sender'])
        self.receiver.intersection_update(info['receiver'])
        self.diff.update(diffs)
        if self.first is None and any(diffs.values()):
            self.first = dict(call=self.calls,layer=layer,diff=diffs)

    def report(self):
        case,mode,length,batch = self.active
        report = dict(rank=self.rank,case=case,mode=mode,length=length,batch=batch,
                      generation=self.generation,variant=self.variant,frames=self.frames,prepares=self.prepares,
                      calls=self.calls,checked=list(self.checked),native=self.native,
                      replaced=list(self.replaced),proof=self.proof)
        if mode=='check':
            report.update(diff=dict(self.diff),first=self.first,layout=self.layouts,local=self.local,
                          widths=list(self.widths),sender=sorted(self.sender or ()),receiver=sorted(self.receiver or ()))
        return report

    def seal(self,case,variant='overlap'):
        require(self.active is not None and self.active[0]==case and self.scope.get() is None
                and variant in self.users,'请求、实现或收尾次序错误')
        self.users.remove(variant)
        if self.users:
            require(self.active[1]=='control','候选臂不允许多个派发')
            return self.report()
        self.t.npu.synchronize()
        result = self.report()
        if self.active[1]=='check':
            # 只有独立的全组逐位核验成功，才允许这个实例以后执行该长度的 on。
            reports = self.vote(result)
            try:
                validate(reports,*self.active,variant=self.variant)
            except RuntimeError:
                # 保留差异供驱动记录。驱动在下一次 arm 前再次强制验证。
                self.ready.pop((self.variant,self.active[2]),None)
            else:
                self.ready[self.variant,self.active[2]] = ([case,self.generation,self.variant,self.active[2]],tuple(self.sequence))
            del self.sequence
        self.active = None
        self.expected = ()
        return result


def arm(worker,case,mode,length,batch=1,*,variant='overlap'):
    spec = trial(case,mode,length,batch)
    require(not hasattr(worker,'_route_on_ctl'),'请使用同一插件下的 selected 对照，不允许叠加旧派发')
    if not hasattr(worker,'_balanced_route_ctl'):
        import torch
        from vllm.distributed import get_tp_group
        from vllm.distributed.parallel_state import get_ep_group
        from vllm_ascend.attention.dsa_v41 import get_forward_context, CUDAGraphMode
        from vllm_ascend.models.deepseek_v41.model import DeepseekV41DecoderLayer
        from vllm_ascend.ops.fused_moe.prepare_finalize import PrepareAndFinalizeWithAll2All
        from vllm_ascend.ops.fused_moe import token_dispatcher
        cfg = getattr(worker.model_runner,'vllm_config',None) or worker.vllm_config
        p = cfg.parallel_config
        require(p.tensor_parallel_size==TP and p.pipeline_parallel_size==p.data_parallel_size==1
                and p.prefill_context_parallel_size==p.decode_context_parallel_size==1
                and cfg.load_config.load_format=='safetensors' and cfg.scheduler_config.max_num_batched_tokens==N,
                '仅支持 TP8 原权重、无上下文并行、2048 行调度')
        worker._balanced_route_ctl = Controller(torch,get_tp_group(),get_ep_group(),int(worker.rank),DeepseekV41DecoderLayer,
                                      PrepareAndFinalizeWithAll2All,token_dispatcher,get_forward_context,CUDAGraphMode.NONE)
    return worker._balanced_route_ctl.arm(spec,variant)


def seal(worker,case,*,variant='overlap'):
    return worker._balanced_route_ctl.seal(case,variant)


def validate(reports,case,mode,length,batch=1,*,variant='overlap'):
    spec = trial(case,mode,length,batch)
    require(sorted(r['rank'] for r in reports)==list(range(TP)), '缺路或重路')
    require(len({r['generation'] for r in reports})==1 and reports[0]['generation']>0, '代次不同')
    require(variant in VARIANTS,'未知派发实现')
    steps = length//N
    for r in reports:
        require(tuple(r[k] for k in ('case','mode','length','batch'))==spec,'请求信息不同')
        require(r['variant']==('control' if mode=='control' else variant),'派发实施模式不同')
        require(r['frames']==r['calls']==r['prepares']==steps*LAYERS, f"派发覆盖不足 {r['rank']}")
        require(r['checked']==[steps if mode=='check' else 0]*LAYERS,'双算覆盖不符')
        require(r['replaced']==[steps if mode=='on' else 0]*LAYERS
                and r['native']==(0 if mode=='on' else steps*LAYERS),'原生或替换执行次数不足')
        proof = r['proof']
        if mode == 'on':
            require(isinstance(proof,list) and len(proof)==4 and proof[2:]==[variant,length] and 0<proof[0]<case
                    and 0<proof[1]<r['generation'] and proof==reports[0]['proof'],'无有效前置核验记录')
        else:
            require(proof is None,'非替换模式意外引用核验记录')
        if mode=='check':
            require(r['diff']==dict.fromkeys(FIELDS,0) and r['first'] is None,
                    f"路 {r['rank']} 同帧差异 {r['diff']} 首次 {r['first']}")
            require(len(r['widths'])==steps*LAYERS and min(r['widths'])>0
                    and 0<=r['local']<=min(sum(r['widths']),S*steps*LAYERS), '派发流量不守恒')
            require(r['layout'] and r['layout']==reports[0]['layout'], '各路索引布局不同')
        else:
            require('diff' not in r and 'widths' not in r,'计时臂出现诊断')
    if mode=='check':
        require(all(sum(x)==N*K for x in zip(*(r['widths'] for r in reports))), '层间收发总数不同')
        for key in ('sender','receiver'):
            require(len(set.intersection(*(set(r[key]) for r in reports)))==1,'无法唯一确定置换方向')
    return True
