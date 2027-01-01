"""常驻引擎内的 TP8 预填充实验。原生、双算和连续输出三种模式。"""
from collections import Counter
from contextvars import ContextVar
from functools import wraps

TP, N, D, LAYERS = 8, 2048, 5120, 20
MODES = ('control', 'check', 'on')
REASONS = ('ok', 'group', 'skip', 'shape', 'tensor', 'exception')


def require(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def trial(case, mode, length, batch):
    require(type(case) is int and 0 < case < 2**31 and mode in MODES, '请求编号或模式不合法')
    require(type(length) is int and 0 < length <= 524288 and length % N == 0
            and type(batch) is int and batch == 1, '仅支持 B1、2048 整块请求')
    return case, mode, length, batch


def pure(ctx, eager_mode, layer):
    """只看主机元数据，保留尾部回放、混批、草稿模型和解码的原有调用。"""
    if ctx.cudagraph_runtime_mode != eager_mode or layer.use_sequence_parallel:
        return False
    extra = getattr(ctx, 'additional_kwargs', {}) or {}
    for key in ('capturing', 'is_draft_model', 'is_draft_model_prefill', 'in_profile_run'):
        if extra.get(key) or getattr(ctx, key, False):
            return False
    md = ctx.attn_metadata
    if md is None:
        return False
    swa = md[layer.self_attn.v41_impl.swa_prefix]
    return (swa.causal is True and swa.num_actual_reqs == swa.num_reqs == swa.num_prefills == 1
            and swa.num_decodes == swa.num_decode_tokens == 0
            and swa.num_input_tokens == swa.num_actual_tokens == swa.num_prefill_tokens == swa.max_query_len == N
            and swa.global_metadata is None and swa.dcp_read_layout is None)


def classify(t, tp, pf, x, padded):
    if (pf.tp_size != TP or pf.tp_rank != tp.rank_in_group
            or pf.moe_config.tp_group.device_group is not tp.device_group):
        return 'group'
    if pf.replace_allreduce or pf.lora_context is not None:
        return 'skip'
    if pf.num_tokens != N or padded != (N, D) or x.shape != (N // TP, D):
        return 'shape'
    if x.dtype != t.bfloat16 or x.device.type != 'npu' or not x.is_contiguous():
        return 'tensor'
    return 'ok'


def contiguous_gather(t, group, x):
    # 独立目的地址。共享专家可能仍在其他流读取原始激活。
    dst = t.empty((N, D), dtype=x.dtype, device=x.device)
    t.distributed.all_gather_into_tensor(dst, x, group=group)
    return dst


def compare(t, native, candidate):
    require(native.shape == candidate.shape == (N, D)
            and native.device == candidate.device and native.dtype == candidate.dtype == t.bfloat16
            and native.is_contiguous() and candidate.is_contiguous(), '原生合并输出契约变化')
    # 每次只归约一层一块，最大 10485760。跨块求和留到 seal 用 Python 整数。
    return (native.view(t.int16) != candidate.view(t.int16)).sum(dtype=t.int32)


def consensus(peers):
    require(len(peers) == TP and all(len(m) == 8 and 0 <= m[-1] < len(REASONS) for m in peers)
            and len({tuple(m[:-1]) for m in peers}) == 1, 'TP8 模式、请求或层序不一致')
    reason = REASONS[max(m[-1] for m in peers)]
    require(reason != 'exception', 'TP8 中有一路无法核实候选条件')
    return reason


class Controller:
    def __init__(self, t, tp, rank, layer_cls, pf_cls, context, eager_mode):
        self.t, self.tp, self.rank = t, tp, rank
        self.active = None
        self.ready = set()
        self.generation = 0
        self.scope = ContextVar('tp_finalize_layer', default=None)
        require(tp.world_size == TP and tp.rank_in_group == rank and 0 <= rank < TP, '需要完整 TP8')
        for group in (tp.device_group, tp.cpu_group):
            require(t.distributed.get_world_size(group) == TP and t.distributed.get_rank(group) == rank,
                    '进程组的大小或顺序与 TP8 不符')
        require(callable(getattr(t.distributed, 'all_gather_into_tensor', None)), '后端缺少连续收集 API')
        with t.inference_mode(False):
            self.peers = [t.empty(8, dtype=t.int64, device='cpu') for _ in range(TP)]
        ffn = layer_cls._forward_ffn
        original = pf_cls.finalize
        require(not any(hasattr(fn, '_tp_finalize') for fn in (ffn, original)), '重复安装')

        @wraps(ffn)
        def track(layer, x, *args, **kwargs):
            if (self.active is None or type(layer) is not layer_cls or not 0 <= layer.layer_idx < LAYERS
                    or x.shape != (N, D) or t.npu.is_current_stream_capturing()
                    or not pure(context(), eager_mode, layer)):
                return ffn(layer, x, *args, **kwargs)
            require(self.scope.get() is None, '预填充 FFN 重入')
            slot = self.scope.set(layer.layer_idx)
            self.frames += 1
            try:
                return ffn(layer, x, *args, **kwargs)
            finally:
                self.scope.reset(slot)

        @wraps(original)
        def finalize(pf, hidden_states, reduce_results, padded_hidden_states_shape=None):
            layer = self.scope.get()
            args = (pf, hidden_states, reduce_results, padded_hidden_states_shape)
            if (layer is None or type(pf) is not pf_cls or t.npu.is_current_stream_capturing()):
                return original(*args)
            return self.run(layer, original, args)

        track._tp_finalize = finalize._tp_finalize = True
        layer_cls._forward_ffn = track
        pf_cls.finalize = finalize

    def vote(self, call, layer, reason='ok'):
        case, mode, length, batch = self.active
        data = (self.generation, case, MODES.index(mode), length, batch, call, layer, REASONS.index(reason))
        with self.t.inference_mode(False):
            msg = self.t.tensor(data, dtype=self.t.int64, device='cpu')
            self.t.distributed.all_gather(self.peers, msg, group=self.tp.cpu_group)
            return consensus([x.tolist() for x in self.peers])

    def arm(self, spec):
        require(self.active is None, '上一请求仍未收尾')
        self.t.npu.synchronize()
        self.active = spec
        self.generation += 1
        self.frames = self.calls = self.native = self.gathers = 0
        self.layers = [0] * LAYERS
        self.fallback = Counter()
        _, mode, length, _ = spec
        valid = mode != 'on' or length in self.ready
        require(self.vote(-1, -1, 'ok' if valid else 'skip') == 'ok', '缺少同长度逐位复核')
        if mode == 'check':
            self.ready.discard(length)
            self.diff = self.t.full((length // N, LAYERS), -1, dtype=self.t.int32, device='npu')
            self.t.npu.synchronize()
        return self.report()

    def run(self, layer, original, args):
        pf, x, _, padded = args
        _, mode, length, _ = self.active
        ordinal, expected = divmod(self.calls, LAYERS)
        require(layer == expected and ordinal < length // N, '完整预填充层次或块数变化')
        self.calls += 1
        try:
            reason = classify(self.t, self.tp, pf, x, padded)
        except Exception:
            if mode != 'check':
                raise
            reason = 'exception'
        if mode == 'check':
            # 额外设备通信只在全组同意后发起。on 已由同长度逐层核验，不插入主机通信。
            reason = self.vote(self.calls, layer, reason)
        if reason != 'ok':
            require(mode != 'on', '已核验的连续收集条件发生变化，禁止单路切换通信')
            self.fallback[reason] += 1
            self.native += 1
            return original(*args)
        self.layers[layer] += 1
        if mode != 'on':
            native = original(*args)
            self.native += 1
            if mode == 'control':
                return native
        result = contiguous_gather(self.t, self.tp.device_group, x)
        self.gathers += 1
        if mode == 'check':
            self.diff[ordinal, layer].copy_(compare(self.t, native, result))
            return native
        return result

    def report(self):
        case, mode, length, batch = self.active
        return dict(rank=self.rank, generation=self.generation, case=case, mode=mode, length=length, batch=batch,
                    frames=self.frames, calls=self.calls, native=self.native, gathers=self.gathers,
                    layers=list(self.layers), fallback=dict(self.fallback))

    def seal(self, case):
        require(self.active is not None and self.active[0] == case and self.scope.get() is None, '收尾请求错误')
        self.t.npu.synchronize()
        self.vote(-2, -1)
        r = self.report()
        if r['mode'] == 'check':
            counts = self.diff.cpu().tolist()
            del self.diff
            r['missing'] = sum(x < 0 for row in counts for x in row)
            r['diff'] = [sum(col) for col in zip(*counts)]
            if (not r['missing'] and not any(r['diff']) and not self.fallback
                    and self.frames == self.calls == self.gathers == self.native == r['length'] // N * LAYERS):
                self.ready.add(r['length'])
        self.active = None
        return r


def arm(worker, case, mode, length, batch=1):
    spec = trial(case, mode, length, batch)
    if not hasattr(worker, '_tp_finalize_ctl'):
        import torch
        from vllm.distributed import get_tp_group
        from vllm_ascend.attention.dsa_v41 import get_forward_context, CUDAGraphMode
        from vllm_ascend.models.deepseek_v41.model import DeepseekV41DecoderLayer
        from vllm_ascend.ops.fused_moe.prepare_finalize import PrepareAndFinalizeWithAll2All
        cfg = getattr(worker.model_runner, 'vllm_config', None) or worker.vllm_config
        p = cfg.parallel_config
        require(p.tensor_parallel_size == TP and p.pipeline_parallel_size == p.data_parallel_size == 1
                and p.prefill_context_parallel_size == p.decode_context_parallel_size == 1
                and cfg.load_config.load_format == 'safetensors' and cfg.scheduler_config.max_num_batched_tokens == N,
                '仅支持 TP8 原权重、无上下文并行、2048 行调度')
        worker._tp_finalize_ctl = Controller(torch, get_tp_group(), int(worker.rank), DeepseekV41DecoderLayer,
                                             PrepareAndFinalizeWithAll2All, get_forward_context, CUDAGraphMode.NONE)
    return worker._tp_finalize_ctl.arm(spec)


def seal(worker, case):
    return worker._tp_finalize_ctl.seal(case)


def validate(reports, case, mode, length, batch=1):
    spec = trial(case, mode, length, batch)
    require(sorted(r['rank'] for r in reports) == list(range(TP)), 'TP8 路号缺失或重复')
    require(len({r['generation'] for r in reports}) == 1 and reports[0]['generation'] > 0, '切换代次不一致')
    total = length // N * LAYERS
    for r in reports:
        require(tuple(r[k] for k in ('case', 'mode', 'length', 'batch')) == spec, '请求信息不同')
        require(not r['fallback'] and r['frames'] == r['calls'] == total and r['layers'] == [length // N] * LAYERS,
                f"连续收集覆盖不足，路 {r['rank']} FFN {r['frames']} 合并 {r['calls']} 回退 {r['fallback']}")
        require(r['native'] == (0 if mode == 'on' else total)
                and r['gathers'] == (0 if mode == 'control' else total), '原生或连续收集次数不同')
        if mode == 'check':
            require(r['missing'] == 0 and r['diff'] == [0] * LAYERS,
                    f"合并位型不一致，路 {r['rank']} 差异 {r['diff']} 缺测 {r['missing']}")
        else:
            require('diff' not in r and 'missing' not in r, '非双算模式输出了检查数据')
    return True
