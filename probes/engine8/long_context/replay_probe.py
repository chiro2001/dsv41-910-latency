"""独立混排诊断。对照不挂钩，检查仅读取主机计数与形状，所有事件在窗口外结算。"""
from collections import Counter
from functools import wraps
from hashlib import sha256
import json
from time import perf_counter_ns

MAX_FRAMES = 2304
COARSE, DETAIL = 96, 8
PER_DETAIL = 96
MAX_EVENTS = 7*COARSE + PER_DETAIL*DETAIL
BATCHES = (1,2,4,8)


def require(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def _counts(swa):
    return [int(getattr(swa,k)) for k in ('num_prefill_tokens','num_decode_tokens','num_prefills','num_decodes')]


def _size(t):
    shape = getattr(t,'shape',())
    return int(shape[0]) if len(shape) else -1


def _comm_context(context):
    # 新版 MRV2 将策略写入 additional_kwargs，旧版在前向上下文直接暴露属性。
    extra = getattr(context,'additional_kwargs',None)
    if not isinstance(extra,dict):
        extra = {}
    def get(name):
        return extra[name] if name in extra else getattr(context,name,None)
    kind = get('moe_comm_type')
    name = getattr(kind,'name',None)
    if not isinstance(name,str):
        name = kind if isinstance(kind,str) else 'unknown'
    method = get('moe_comm_method')
    def number(key):
        value = get(key)
        return int(value) if isinstance(value,int) else -1
    return [name,type(method).__name__ if method is not None else 'unknown',
            number('num_tokens'),number('padded_num_tokens'),_size(get('mc2_mask'))]


def _plan(batch,plan):
    n = batch.num_reqs
    offsets = batch.query_start_loc_np
    rows = [int(offsets[j+1]-offsets[j]) for j in range(n)]
    flags = [int(bool(x)) for x in batch.is_prefilling_np[:n]]
    kept = [int(x) for x in plan.kept_lens[:n]]
    return dict(rows=rows,flags=flags,kept=kept,plan_rows=int(plan.num_tokens),
                floor=plan.decoder_replay_floor is not None,local_skip=bool(plan.skip_all_local))


def _distribution(rows,flags):
    return [sum(n for n,p in zip(rows,flags) if p),sum(n for n,p in zip(rows,flags) if not p),
            sum(flags),len(flags)-sum(flags)]


class Trace:
    def __init__(self,backend,context,rank,expected):
        self.backend,self.context,self.rank = backend,context,rank
        self.bank = [backend.Event(enable_timing=True) for _ in range(MAX_EVENTS)]
        for event in self.bank:
            event.record()
        backend.synchronize()
        self.used = self.coarse = self.detail = 0
        self.stride = max(1,(expected+79)//80)
        self.period = max(1,(expected+5)//6)
        self.frames,self.windows,self.patches = [],[],[]
        self.current,self.pending = None,None
        self.level = -1
        self.notes = Counter()
        self.roles = {}
        self.profile = False
        self.last_mix = None

    def _start(self,layer,n):
        if self.backend.is_current_stream_capturing():
            return
        pending,self.pending = self.pending,None
        if pending is None:
            # 兼容运行时直接复用外层 metadata 的路径。捕获和纯解码不在诊断范围。
            context = self.context()
            data = getattr(context,'attn_metadata',None)
            if not isinstance(data,dict):
                return
            swa = data.get(layer.self_attn.v41_impl.swa_prefix)
            if swa is None or not swa.num_prefills:
                return
            self.notes['no_plan'] += 1
            dist = _counts(swa)
        else:
            dist = _distribution(pending['rows'],pending['flags'])
            if not dist[2]:
                return
        k = len(self.frames)+1
        require(k<=MAX_FRAMES,'超出预填充帧上限')
        change = (dist[2],dist[3])!=self.last_mix
        self.last_mix = (dist[2],dist[3])
        fine = self.detail<DETAIL and (change or (k-1)%self.period==0)
        near = pending is not None and any(keep>1 and pre for keep,pre in zip(pending['kept'],pending['flags']))
        coarse = self.coarse<COARSE and (fine or change or near or n!=2048 or (k-1)%self.stride==0)
        self.profile = fine and coarse
        self.current = dict(k=k,dist=dist,plan=pending,widths=[0]*40,actual=[0]*40,
                            cache_rows=0,rebase=0,cut_rebase=0,rebase_cells=0,head=[],late=[],comm=[])
        self.seq = 0
        self.t0 = perf_counter_ns()
        self.coarse_now = coarse
        if coarse:
            self.coarse += 1
            self.stream = self.backend.current_stream()
            self.edges = {'start':self.stamp()}
            self.ranges = {}
            self.routes = []
            self.extras = 0
        if self.profile:
            phase = self.detail%5
            self.selected = {14,20,*range(21+phase,40,5)}
            self.detail += 1

    def stamp(self):
        require(self.used<MAX_EVENTS,'事件预算不足')
        i = self.used
        self.used += 1
        self.bank[i].record()
        return i

    def edge(self,name):
        if not self.coarse_now or name in self.edges:
            return
        if self.backend.current_stream()!=self.stream:
            self.notes['other_stream_'+name] += 1
            return
        self.edges[name] = self.stamp()

    def span(self,name,fn,*args,**kwargs):
        level = self.level
        if not self.profile or level not in self.selected:
            return fn(*args,**kwargs)
        if self.extras+2>PER_DETAIL or (level,name) in self.ranges:
            self.notes['repeat_or_cap_'+name] += 1
            return fn(*args,**kwargs)
        if self.backend.current_stream()!=self.stream:
            self.notes['other_stream_'+name] += 1
            return fn(*args,**kwargs)
        self.extras += 2
        begin = self.stamp()
        value = fn(*args,**kwargs)
        if self.backend.current_stream()==self.stream:
            self.ranges[level,name] = (begin,self.stamp())
        else:
            self.notes['stream_switch_'+name] += 1
        return value

    def planned(self,fn,state,inputs,*args,**kwargs):
        plan = fn(state,inputs,*args,**kwargs)
        batch = inputs.batch
        if not batch.is_dummy and batch.num_reqs and len(plan.kept_lens)==batch.num_reqs:
            if self.pending is not None and any(self.pending['flags']):
                self.notes['stale_plan'] += 1
            self.pending = _plan(batch,plan)
        return plan

    def layer(self,fn,layer,*args,**kwargs):
        i = layer.layer_idx
        if i!=0 and self.current is None:
            return fn(layer,*args,**kwargs)
        rows = int((args[0] if args else kwargs['positions']).numel())
        if i==0:
            require(self.current is None,'预填充帧嵌套')
            self._start(layer,rows)
            if self.current is None:
                return fn(layer,*args,**kwargs)
        require(i==self.seq and 0<=i<40,'层执行顺序异常')
        if i==20:
            self.edge('late_start')
        self.current['widths'][i] = rows
        self.level = i
        self.seq += 1
        result = self.span('layer',fn,layer,*args,**kwargs)
        self.level = -1
        if i==39:
            self.edge('late_end')
        return result

    def prep(self,fn,impl,*args,**kwargs):
        i = self.level
        if i>=0:
            meta = args[2] if len(args)>2 else kwargs['metadata']
            swa = meta.swa
            f = self.current
            f['actual'][i] = int(swa.num_actual_tokens)
            if i not in self.roles:
                role = impl.role
                self.roles[i] = [int(role.compress_ratio or 0),int(role.is_kv_source),int(role.is_index_source)]
            if i in (0,20):
                f['head' if i==0 else 'late'] = _counts(swa)
                f['comm'].append(_comm_context(self.context()))
            if getattr(swa,'replay_block_table',None) is not None:
                f['rebase'] += 1
                blocks = getattr(swa,'replay_cache_blocks',None)
                if blocks is not None:
                    f['rebase_cells'] += int(blocks.numel())
                if i==20:
                    f['cut_rebase'] = 1
        return self.span('prep',fn,impl,*args,**kwargs)

    def cache(self,fn,impl,*args,**kwargs):
        if self.current is None or self.level!=-1 or self.seq!=20:
            return fn(impl,*args,**kwargs)
        self.current['cache_rows'] += _size(args[1] if len(args)>1 else kwargs['hidden_states'])
        self.edge('cache_start')
        result = fn(impl,*args,**kwargs)
        self.edge('cache_end')
        return result

    def tail(self,fn,replay,*args,**kwargs):
        f = self.current
        if f is None:
            return fn(replay,*args,**kwargs)
        require(self.seq==20,'实际切点不是第 20 层')
        t1 = perf_counter_ns()
        f['path'] = 'skip' if replay.skip_decoder else 'compact' if replay.rows is not None else 'full'
        f['selected'] = int(replay.rows.numel()) if replay.rows is not None else 0
        f['window'] = int(replay.window)
        f['write'] = replay.write_batch_kv is not None
        f['buffers'] = len(replay.row_buffers)
        self.edge('cut')
        output = fn(replay,*args,**kwargs)
        self.edge('stop')
        t2 = perf_counter_ns()
        require(self.seq==(20 if f['path']=='skip' else 40),'回放层数与实际分支不一致')
        f['host_us'] = [(t1-self.t0)//1000,(t2-t1)//1000]
        if self.coarse_now:
            self.windows.append((f['k'],self.edges,self.ranges,self.routes))
        self.frames.append(f)
        self.profile = False
        self.current = None
        return output

    def operation(self,fn,name,*args,**kwargs):
        if not self.profile or self.level<0:
            return fn(*args,**kwargs)
        out = self.span(name,fn,*args,**kwargs)
        if name.endswith('_dispatch') or name.endswith('_combine'):
            field = 'token_dispatch_input' if name.endswith('_dispatch') else 'hidden_states'
            arg = args[1] if len(args)>1 else kwargs.get(field)
            before = getattr(arg,'hidden_states',arg)
            after = getattr(out,'hidden_states',out)
            if len(self.routes)<96:
                self.routes.append([self.level,name,_size(before),_size(after)])
            else:
                self.notes['routes_full'] += 1
        return out

    def install(self,layer,tail,state,dsa,dispatch,gmm=None):
        def patch(cls,method,wrap):
            previous = getattr(cls,method)
            own = method in vars(cls)
            @wraps(previous)
            def observe(*a,**kw):
                return wrap(previous,*a,**kw)
            self.patches.append((cls,method,previous,observe,own))
            setattr(cls,method,observe)
        def op(cls,method,name):
            patch(cls,method,lambda f,*a,**kw:self.operation(f,name,*a,**kw))
        def exact(fn,obj,*args,**kw):
            if type(obj) is not layer:
                return fn(obj,*args,**kw)
            return self.layer(fn,obj,*args,**kw)
        try:
            patch(layer,'forward',exact)
            patch(tail,'__call__',self.tail)
            patch(state,'_build_replay_plan',self.planned)
            patch(dsa,'_prepare_inputs_and_caches',self.prep)
            patch(dsa,'_update_caches',self.cache)
            op(dsa,'_select_sparse_indices','select')
            op(dsa,'_forward_attention','sparse')
            op(layer,'_forward_ffn','ffn')
            if gmm is not None:
                op(gmm,'apply','experts')
            for cls,tag in dispatch:
                op(cls,'token_dispatch',tag+'_dispatch')
                op(cls,'token_combine',tag+'_combine')
        except BaseException:
            self.restore()
            raise

    def restore(self):
        for cls,name,previous,ours,own in reversed(self.patches):
            require(getattr(cls,name) is ours,'诊断期间出现其他插件修改')
            if own:
                setattr(cls,name,previous)
            else:
                delattr(cls,name)
        self.patches.clear()

    def finish(self):
        self.restore()
        require(self.current is None and self.frames,'预填充帧缺失或未收尾')
        self.backend.synchronize()
        def elapsed(i,j):
            return round(self.bank[i].elapsed_time(self.bank[j])*1000,3)
        points = []
        for k,edges,ranges,routes in self.windows:
            us = {}
            for label,a,b in (('frame','start','stop'),('head','start','cut'),('tail','cut','stop'),
                              ('cache','cache_start','cache_end'),('late','late_start','late_end'),
                              ('before_late','cut','late_start'),('after_late','late_end','stop')):
                if a in edges and b in edges:
                    us[label] = elapsed(edges[a],edges[b])
            points.append(dict(k=k,us=us,routes=routes,spans=[
                [i,label,elapsed(a,b)] for (i,label),(a,b) in ranges.items()]))
        canonical = [{k:v for k,v in f.items() if k!='host_us'} for f in self.frames]
        digest = sha256(json.dumps(canonical,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        return dict(frames=self.frames if self.rank==0 else [],n=len(self.frames),signature=digest,
                    roles=[self.roles.get(i) for i in range(40)],points=points,events=self.used,
                    details=self.detail,notes=dict(self.notes))


def _install(worker,expected):
    import torch
    from vllm.forward_context import get_forward_context
    from vllm_ascend.models.deepseek_v41.model import DeepseekV41DecoderLayer
    from vllm_ascend.models.deepseek_v41.decoder_replay_layers import AscendDecoderReplayLayers
    from vllm_ascend.models.deepseek_v41.decoder_replay_state import DecoderReplayState
    from vllm_ascend.attention.dsa_v41 import AscendDSAV41Impl
    from vllm_ascend.ops.fused_moe import token_dispatcher as d
    from vllm_ascend.quantization.methods.w4a8.w4a8 import AscendW4A8DynamicFusedMoEMethod as Gmm
    dispatch = ((d.TokenDispatcherWithAll2AllV,'a2a'),(d.TokenDispatcherWithMC2,'mc2'),
                (d.TokenDispatcherWithAllGather,'ag'))
    trace = Trace(torch.npu,get_forward_context,int(worker.rank),expected)
    trace.install(DeepseekV41DecoderLayer,AscendDecoderReplayLayers,DecoderReplayState,AscendDSAV41Impl,dispatch,Gmm)
    return trace


def arm(worker,i,mode,length,batch):
    require(mode in ('control','check') and batch in BATCHES and length in (8192,131072,524288),'参数错误')
    require(getattr(worker,'_mixed_path_trace',None) is None,'诊断重入')
    trace = _install(worker,length*batch//2048) if mode=='check' else None
    worker._mixed_path_trace = (i,mode,length,batch,trace)


def seal(worker,i):
    state = getattr(worker,'_mixed_path_trace',None)
    require(state and i==state[0],'收尾编号错误')
    _,mode,length,batch,trace = state
    worker._mixed_path_trace = None
    data = dict(rank=int(worker.rank),case=i,mode=mode,length=length,batch=batch)
    if trace is not None:
        data.update(trace.finish())
    return data


def validate(reports,i,mode,length,batch):
    require(mode in ('control','check') and sorted(r['rank'] for r in reports)==list(range(8)),'路号或模式')
    for r in reports:
        require(tuple(r[k] for k in ('case','mode','length','batch'))==(i,mode,length,batch),'请求信息')
    if mode=='control':
        require(all('frames' not in r for r in reports),'对照不采样')
        return True
    main = next(r for r in reports if r['rank']==0)
    frames = main['frames']
    require(0<len(frames)<=MAX_FRAMES and len(frames)>=batch*length//2048-1,'覆盖不全')
    canonical = [{k:v for k,v in f.items() if k!='host_us'} for f in frames]
    check = sha256(json.dumps(canonical,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    require(check==main['signature'],'主路记录摘要异常')
    for r in reports:
        require(r['signature']==main['signature'] and r['n']==len(frames) and r['roles']==main['roles'],
                '各路行数、分布或执行分支不一致')
        require(0<r['events']<=MAX_EVENTS and 0<r['details']<=DETAIL and
                0<len(r['points'])<=COARSE and not r['notes'].get('stale_plan'), '采样或调度顺序异常')
        require(all(0<p['k']<=len(frames) and {'frame','head','tail'}<=p['us'].keys() for p in r['points']),
                '缺少主流区段')
    for k,f in enumerate(frames,1):
        require(f['k']==k and len(f['widths'])==len(f['actual'])==40,'帧索引或层数')
        require(f['path'] in ('skip','compact','full'),'未知回放分支')
        n = 20 if f['path']=='skip' else 40
        require(len(f['comm'])==n//20 and len(f['head'])==4 and len(f['late'])==(4 if n==40 else 0),
                '缺少上下文或预填充元数据')
        require(all(0<a<=w for a,w in zip(f['actual'][:n],f['widths'][:n])) and
                not any(f['actual'][n:]+f['widths'][n:]),'有效行与执行行不符')
        if f['plan'] is not None:
            pl = f['plan']
            require(sum(pl['rows'])==f['actual'][0] and
                    (n==20 or sum(pl['kept'])==f['actual'][20]),'保留行与层调用不符')
    return True
