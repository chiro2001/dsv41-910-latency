"""根据当前调度表按请求簇拆分 C2 预填充。只在空闲 worker 的 RPC 边界切换模式。"""
from collections import Counter
from functools import wraps
from qli_fast import fast_plan, USED, SIZE

LAYERS = (2, 8, 14)
TP = 8
N = 2048
TOPK = 512
MODES = ('control', 'check', 'on')
REASONS = ('eligible', 'other_batch', 'not_prefill', 'other_rows', 'other_path',
           'metadata', 'query', 'cache', 'buffers', 'exception')
FIELDS = ('raw', 'ordered', 'lengths', 'positions', 'metadata')


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def spec(case, mode, length, batch):
    require(type(case) is int and 0 <= case < 2**31 and mode in MODES
            and type(length) is int and 0 < length <= 525440
            and type(batch) is int and batch in (1, 2, 4, 8), 'C2 调用参数越界')
    return case, mode, length, batch


def decision(messages):
    """主机侧固定长度投票，任一路不支持则全部走原生，同步异常先于设备集合通信。"""
    require(len(messages) == TP and len({tuple(x[:7]) for x in messages}) == 1,
            'C2 工作进程的代次、模式、步骤或层号不同')
    require(all(len(x) == 9 and 0 <= x[7] < len(REASONS) for x in messages), 'C2 投票格式异常')
    reason = REASONS[max(x[7] for x in messages)]
    require(reason != 'exception', 'C2 有工作进程在准入时异常')
    if reason == 'eligible' and len({x[8] for x in messages}) != 1:
        return 'metadata'
    return reason


def classify(t, impl, attn, pos, md, prep, cache, src, batch, eager):
    """不读取设备张量值。用同一批已有的源缓存和投影，禁止 PCP/DCP 与解码图。"""
    swa = md.swa
    nr = swa.num_reqs
    if (not eager or swa.causal is not True or not 1<=nr<=batch or swa.num_actual_reqs != nr
            or swa.num_prefills<1 or swa.num_decodes+swa.num_prefills!=nr):
        return 'not_prefill'
    if (pos.shape != (N,) or swa.num_actual_tokens != N or swa.num_input_tokens != N
            or swa.num_prefill_tokens+swa.num_decode_tokens != N):
        return 'other_rows'
    role = impl.role
    if (not role.is_index_source or not role.is_kv_source or role.compress_ratio != 2
            or role.is_candidate_source or role.uses_candidate_filter or (prep is not None and impl._can_use_mqa(prep, md))
            or attn.indexer.packed_cache_ops is not None or attn.indexer.compress_ratio != 2
            or attn.indexer.index_topk != TOPK or impl.topology.candidate_topk_blocks != 2048
            or impl.topology.candidate_block_size != 8 or getattr(attn, 'uses_a5_packed_cache', False)):
        return 'other_path'
    dev = pos.device
    def tensor(x, dtype, shape):
        return x is not None and x.shape == shape and x.dtype == dtype and x.device == dev
    if (dev.type != 'npu' or pos.dtype not in (t.int32, t.int64)
            or src is not md.indexer.cache or src.cache_kind != 'index_k'
            or src.compress_ratio != 2 or src.storage_block_size != 64 or src.logical_block_size != 128
            or src.max_query_len!=swa.max_query_len or src.num_actual_tokens!=N or src.num_input_tokens!=N
            or src.num_actual_reqs!=nr or src.num_reqs!=nr or src.global_metadata is not None
            or src.dcp_read_layout is not None or type(src.max_cache_seq_len) is not int
            or not tensor(src.query_start_loc,t.int32,(nr+1,))
            or not tensor(src.cache_seq_lens,t.int32,(nr,))
            or not tensor(src.cmp_residual,t.int32,(nr,))
            or src.block_table.ndim!=2 or src.block_table.shape[0]!=nr
            or src.block_table.dtype!=t.int32 or src.block_table.device!=dev
            or src.qli_metadata is None or src.qli_metadata.device!=dev
            or src.qli_metadata.numel()!=SIZE or src.qli_metadata.dtype!=t.int32
            or not src.qli_metadata.is_contiguous()):
        return 'metadata'
    if (prep is None or not tensor(prep.quantized_query, t.int8, (N, 32, 128))
            or not tensor(prep.query_scale, t.float16, (N, 32))
            or not tensor(prep.weights, t.float32, (N, 32))):
        return 'query'
    if len(cache) != 2:
        return 'cache'
    key, scale = cache
    if (key.ndim != 4 or key.shape[0] <= 0
            or not tensor(key, t.int8, (key.shape[0], 64, 1, 128))
            or not tensor(scale, t.float16, (key.shape[0], 64, 1, 1))):
        return 'cache'
    shared = attn.shared_state
    if (not tensor(shared.topk_indices[:N], t.int32, (N, TOPK))
            or shared.topk_lengths is None or not tensor(shared.topk_lengths[:N], t.int32, (N, 1))):
        return 'buffers'
    return 'eligible'


def describe(t, src):
    # 在原生等待 INDEXER 完成后一次读取真实边界和分段。禁用用户请求内容及拒绝采样结果作为计划键。
    count = src.num_reqs
    values = t.cat((src.query_start_loc.flatten(), src.cache_seq_lens.flatten(),
                    src.cmp_residual.flatten(), src.qli_metadata.flatten()[:USED])).cpu().tolist()
    require(len(values) == 3*count+1+USED, 'C2 metadata size')
    cu = tuple(values[:count+1])
    keys = values[count+1:2*count+1]
    residual = values[2*count+1:3*count+1]
    require(all(v in (0,1) for v in residual) and cu[-1] == N, 'C2 residual')
    ends = tuple(2*k+r for k,r in zip(keys,residual))
    return cu, ends, tuple(values[-USED:])


def prepare_plan(t, key, rank):
    cu, ends, raw = key
    require(len(raw) == USED and cu[-1] == N, 'C2 input')
    v, pitch, remap = fast_plan(key,rank)
    require(tuple(range(v.requests[0], v.requests[-1]+1)) == v.requests, 'C2 pages')
    def tensor(x, dtype=None):
        return t.tensor(x, dtype=t.int32 if dtype is None else dtype, device='npu')
    params = dict(cu_seqlens_q=tensor(v.cu), seqused_k=tensor(v.keys),
                  cmp_residual_k=tensor(v.residual), max_seqlen_q=v.max_query_len,
                  layout_q='TND', layout_k='PA_BBND', mask_mode=3, cmp_ratio=2)
    return v, pitch, tensor(remap,t.int64) if pitch*TP!=N else None, tensor(v.meta), params


def part_qli(t, job, prep, cache, src):
    v, pitch, _, plan, params = job
    key, key_scale = cache
    sl = slice(v.first,v.stop)
    block_table = src.block_table[v.requests[0]:v.requests[-1]+1]
    ids, _, _, _ = t.ops._C_ascend.npu_quant_lightning_indexer_v3(
        prep.quantized_query[sl], key, prep.weights[sl].to(t.float16), prep.query_scale[sl],
        key_scale.squeeze(-1), TOPK, 2, block_table=block_table,
        metadata=plan.view_as(src.qli_metadata), candidate_topk_index=None,
        candidate_block_length=None, candidate_mode=3, candidate_topk_blocks=2048,
        candidate_block_size=8, **params)
    require(ids.dtype==t.int32 and ids.shape==(v.rows,1,TOPK), 'QLI local shape')
    local = ids.squeeze(1).contiguous()
    if v.rows < pitch:
        local = t.cat((local,local.new_zeros((pitch-v.rows, TOPK))), dim=0)
    return local


def unpad(t, job, merged):
    pitch, remap = job[1:3]
    require(merged.shape==(TP*pitch,TOPK) and merged.dtype==t.int32, 'C2 gather shape')
    if remap is not None:
        merged=t.index_select(merged,0,remap)
    return merged


def expected_positions(t, key):
    cu, ends, _ = key
    return t.tensor([i for a,b,e in zip(cu, cu[1:], ends) for i in range(e-b+a,e)],
                    dtype=t.int64, device='npu')



class Controller:
    tag='_c2_controller'

    def aggregate(self,job,local,pos,dst,counts,check):
        merged = unpad(self.t,job,self.tp.all_gather(local,dim=0))
        self.gathers += 1
        require(merged.shape == (N, TOPK) and merged.dtype == self.t.int32, 'TP8 聚合形状错误')
        selected = self.prepare(merged, pos, 2, indices_output=dst, lengths_output=counts)
        return merged,selected

    def __init__(self, t, tp, rank, dsa, indexer, eager):
        self.t, self.tp, self.rank, self.dsa, self.eager = t, tp, rank, dsa, eager
        self.active = None
        self.reference = None
        self.orig = dsa.AscendDSAV41Impl._select_sparse_indices
        self.prepare = indexer.prepare_indexer_indices
        self.generation = 0
        self.checked = {}
        require(not hasattr(self.orig, self.tag), 'C2 入口已被包装')
        require(tp.world_size == TP and tp.rank_in_group == rank
                and t.distributed.get_world_size(tp.cpu_group) == TP
                and t.distributed.get_rank(tp.cpu_group) == rank, '需要完整的 TP8 通信组')
        with t.inference_mode(False):
            self.message = t.empty(9, device='cpu', dtype=t.int64)
            self.peers = [t.empty_like(self.message) for _ in range(TP)]
        self.block = None
        t.npu.synchronize()

        @wraps(self.prepare)
        def capture(selected, positions, ratio, *args, **kwargs):
            if self.reference is not None:
                require(not self.reference and ratio == 2, 'C2 参考调用重入或压缩率变化')
                self.reference.append(selected)
            return self.prepare(selected, positions, ratio, *args, **kwargs)

        @wraps(self.orig)
        def select(impl, attn, positions, metadata, *, prepared_indexer):
            if (self.active is None or impl.role.layer_idx not in LAYERS
                    or not impl.role.is_index_source or impl.role.compress_ratio != 2):
                return self.orig(impl, attn, positions, metadata, prepared_indexer=prepared_indexer)
            return self.select(impl, attn, positions, metadata, prepared_indexer)

        setattr(select,self.tag,self)
        dsa.AscendDSAV41Impl._select_sparse_indices = select
        indexer.prepare_indexer_indices = capture

    def vote(self, marker, layer, reason='eligible', upper=-1):
        # 使用现有 TP CPU 组。此处只传主机整数，不提取 NPU 数据。
        case, mode, length, batch = self.active
        msg = [self.generation, case, MODES.index(mode), length, batch, marker, layer,
               REASONS.index(reason), upper]
        with self.t.inference_mode(False):
            self.message.copy_(self.t.tensor(msg, dtype=self.t.int64, device='cpu'))
            self.t.distributed.all_gather(self.peers, self.message, group=self.tp.cpu_group)
            return decision([peer.tolist() for peer in self.peers])

    def arm(self, trial):
        require(self.active is None and self.reference is None, '上一代未收尾')
        self.t.npu.synchronize()
        self.active = trial
        self.generation += 1
        self.steps = self.calls = self.gathers = 0
        self.fallback = Counter()
        self.per_layer = Counter()
        self.diagnostic = {}
        _, mode, length, batch = trial
        self.mixed = 0
        self.hist = Counter()
        self.plans_built = self.reused = 0
        self.block = None
        self.expected = self.checked.get((length,batch))
        valid = mode!='on' or self.expected is not None
        require(self.vote(-1, -1, 'eligible' if valid else 'metadata') == 'eligible',
                'on 之前要求本引擎各路通过同长度 C2 check')
        if mode == 'check':
            self.checked.pop((length,batch),None)
            t = self.t
            self.diffs = t.zeros((len(LAYERS), len(FIELDS)), dtype=t.int32, device='npu')
            t.npu.synchronize()
        return self.report()

    def report(self):
        case, mode, length, batch = self.active
        return dict(rank=self.rank, case=case, mode=mode, length=length, batch=batch,
                    generation=self.generation, calls=self.calls, eligible=self.steps,
                    layers=[self.per_layer[i] for i in LAYERS], gathers=self.gathers,
                    fallback=dict(self.fallback), diagnostic=self.diagnostic, mixed=self.mixed, hist=dict(self.hist), plans=self.plans_built,reused=self.reused)

    def seal(self, case):
        require(self.active is not None and self.active[0] == case and self.reference is None, '收尾代次错误')
        self.t.npu.synchronize()
        self.vote(-2, -1)
        report = self.report()
        if self.active[1] == 'check':
            report['diff'] = self.diffs.cpu().tolist()
            length = self.active[2]
            if report['diff']==[[0]*len(FIELDS) for _ in LAYERS] and self.steps>0:
                self.checked[length,self.active[3]]=dict(self.hist)
            del self.diffs
        if self.active[1]=='on':
            require(dict(self.hist)==self.expected,'check/on 调用形状不同')
        self.block = None
        self.active = None
        return report

    def select(self, impl, attn, pos, md, prep):
        _, mode, _, batch = self.active
        layer = impl.role.layer_idx
        native = lambda: self.orig(impl, attn, pos, md, prepared_indexer=prep)
        self.calls += 1
        if mode=='control':
            self.fallback['control']+=1
            return native()
        if pos.shape!=(N,):
            self.fallback['tail']+=1
            return native()
        require(not self.t.npu.is_current_stream_capturing(),'不可覆盖解码图')
        error = None
        cache = src = None
        try:
            cache, src = impl._read_index_cache(attn, md.indexer.cache)
            reason = classify(self.t, impl, attn, pos, md, prep, cache, src, batch, self.eager())
            upper = int(src.max_cache_seq_len) if reason == 'eligible' else -1
        except Exception as exc:
            reason, upper, error = 'exception', -1, exc
        if mode == 'on':
            # 不允许任一路在已排定的 AllGather 前自行改道。异常必须中止整个请求。
            if reason != 'eligible':
                raise RuntimeError(f'C2 已核验计划与 on 调用不同，调用 {self.calls} 层 {layer} 原因 {reason}') from error
            accepted = 'eligible'
        else:
            try:
                accepted = self.vote(self.calls, layer, reason, upper)
            except RuntimeError as exc:
                if error is not None:
                    raise exc from error
                raise
        if accepted != 'eligible':
            self.fallback[accepted] += 1
            if (mode == 'check' and pos.shape[0] == N and reason != 'eligible' and reason not in self.diagnostic):
                def shape(x):
                    return [list(x.shape), str(x.dtype)] if x is not None else None
                self.diagnostic[reason] = dict(
                    layer=layer, rows=md.swa.num_actual_tokens, prefill=md.swa.num_prefills,
                    requests=md.swa.num_reqs, query=shape(getattr(prep, 'quantized_query', None)),
                    scales=shape(getattr(prep, 'query_scale', None)), weights=shape(getattr(prep, 'weights', None)),
                    cache=[shape(x) for x in cache], physical=src.storage_block_size, logical=src.logical_block_size)
            return native()
        require(layer == LAYERS[self.steps % 3], 'C2 层次序异常')
        self.steps += 1
        self.per_layer[layer] += 1
        output = attn.shared_state.topk_indices[:N]
        lengths = attn.shared_state.topk_lengths[:N]
        if mode == 'check':
            # 参考路径原样写入引擎。原入口已等待量化完成事件和 INDEXER 元数据。
            self.reference = []
            try:
                original = native()
                require(len(self.reference) == 1, '没有拿到原生原始 TopK')
                raw_ref = self.reference[0]
            finally:
                self.reference = None
            dst, counts = self.t.empty_like(output), self.t.empty_like(lengths)
        else:
            if prep.quantize_done is not None:
                self.t.npu.current_stream().wait_event(prep.quantize_done)
            self.dsa.wait_for_device_metadata(self.dsa.DeviceMetadataStage.INDEXER, id(src.qli_metadata))
            dst, counts = output, lengths
        # 同一前向内三个源层共用一次性发布的 INDEXER 元数据，跨块绝不复用。
        signature=(src.query_start_loc,src.cache_seq_lens,src.cmp_residual,src.qli_metadata)
        if layer==LAYERS[0] or self.block is None or any(a is not b for a,b in zip(self.block[0],signature)):
            key=describe(self.t,src)
            job=prepare_plan(self.t,key,self.rank)
            self.block=signature,key,job
            self.plans_built+=1
        else:
            _,key,job=self.block
            if mode=='check':
                require(describe(self.t,src)==key,'同一块内原生调度描述被覆写')
            self.reused+=1
        if layer==LAYERS[-1]:
            self.block=None
        self.hist[str(key[0])] += 1
        self.mixed += int(len(key[1])>1)
        local = part_qli(self.t,job,prep,cache,src)
        merged,selected=self.aggregate(job,local,pos,dst,counts,mode=='check')
        if mode == 'check':
            # 每路都与完整原生输出核对。设备归约，seal 才读取结果。
            require(raw_ref.shape == merged.shape and raw_ref.dtype == merged.dtype, '原生 TopK 契约变化')
            idx = LAYERS.index(layer)
            def diff(a,b):
                return (a!=b).sum(dtype=self.t.int32)
            stats = (diff(merged,raw_ref),diff(selected,original),diff(counts,lengths),
                     diff(pos,expected_positions(self.t,key)),diff(src.query_start_loc[-1:],N))
            self.diffs[idx].add_(self.t.stack(stats))
            return original
        return selected


def arm(worker, case, mode, length, batch=1, *, controller=Controller, attr='_c2_rows_controller'):
    trial = spec(case, mode, length, batch)
    if not hasattr(worker,attr):
        import torch
        from vllm.distributed import get_tp_group
        from vllm_ascend.attention import dsa_v41 as dsa
        from vllm_ascend.models.deepseek_v41 import indexer
        cfg = getattr(worker.model_runner, 'vllm_config', None) or worker.vllm_config
        p = cfg.parallel_config
        require(p.tensor_parallel_size == TP and p.pipeline_parallel_size == p.data_parallel_size == 1
                and p.prefill_context_parallel_size == p.decode_context_parallel_size == 1
                and cfg.load_config.load_format == 'safetensors' and cfg.scheduler_config.max_num_batched_tokens == N,
                '需真实权重、TP8、无 PCP/DCP、2048 预算')
        def eager():
            return dsa.get_forward_context().cudagraph_runtime_mode == dsa.CUDAGraphMode.NONE
        setattr(worker,attr,controller(torch,get_tp_group(),int(worker.rank),dsa,indexer,eager))
    return getattr(worker,attr).arm(trial)


def seal(worker, case):
    return worker._c2_rows_controller.seal(case)


def validate(reports, case, mode, length, batch=1):
    trial = spec(case, mode, length, batch)
    require(sorted(r['rank'] for r in reports) == list(range(TP)), 'C2 复核缺路或重复')
    require(len({r['generation'] for r in reports}) == 1 and reports[0]['generation'] > 0, 'C2 代次不同')
    require(len({r['calls'] for r in reports}) == 1 and
            len({tuple(sorted(r['fallback'].items())) for r in reports}) == 1, 'C2 各路调用或回退不一致')
    require(len({tuple(sorted(r['hist'].items())) for r in reports})==1,'各路形状不同')
    for r in reports:
        require(tuple(r[k] for k in ('case','mode','length','batch'))==trial, 'C2 请求元信息不同')
        require(r['eligible']==r['gathers']==sum(r['layers'])==sum(r['hist'].values())
                and len(set(r['layers']))==1 and not r['diagnostic'], 'C2 形状或覆盖异常')
        require(r['calls']==r['eligible']+sum(r['fallback'].values()),'调用总数')
        require(r['plans']+r['reused']==r['eligible'] and 0<=r['reused']<=2*r['plans'],'分片调度覆盖错误')
        if mode=='control':
            require(not r['eligible'] and r['calls']>=3*length//N,'原生控制')
        else:
            require(set(r['fallback'])<={'tail'} and r['layers'][0]>=length*batch//N-1,
                    f"C2 形状覆盖不全 {r['fallback']}")
            require(batch==1 or r['mixed']>=3, '没有覆盖混合请求')
        if mode == 'check':
            require(r['diff'] == [[0]*len(FIELDS) for _ in LAYERS],
                    f"C2 逐位差异，路 {r['rank']}，列 {FIELDS}，差异 {r['diff']}")
        else:
            require('diff' not in r, '非检查模式出现双算')
