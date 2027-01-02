"""在专用 vLLM-Ascend 工作进程加载模型前安装四档索引投影。"""
from functools import wraps
from pathlib import Path


ROWS = (6, 12, 24, 48)
LAYERS = (2, 8, 14, 20, 24, 28, 32, 36)


def verify_capture(workers):
    expected = sorted((n, layer) for n in ROWS for layer in LAYERS)
    if len(workers) != 8 or any(sorted(map(tuple, tags)) != expected for tags in workers):
        raise ValueError('需要八路各自捕获全部四档和八层')
    if any(tags != workers[0] for tags in workers):
        raise ValueError('索引入口的捕获顺序不一致')


def verify_counts(tags, values):
    """每批单路的图回放计数。无调用的桶保留零值，由上层核对预期形状。"""
    result = {}
    for (n, layer), row in zip(tags, values, strict=True):
        if len(row) != 8 or not 0 <= row[0] == row[-1] < 1024:
            raise ValueError('图内计数不完整')
        if any(row[1:-1]):
            raise ValueError(f'行数 {n} 层 {layer} 出现位差或非有限尺度')
        if result.setdefault(n, row[0]) != row[0]:
            raise ValueError('同一形状的层间计数不符')
    return result


def install_ix(worker, *, check=True):
    """每进程一次。校验时保留原生返回值，正式计时创建新进程并关闭校验。"""
    if not __debug__:
        raise RuntimeError('需要启用断言')
    import torch
    import torch_npu as npu
    from vllm_ascend.worker.v2.model_runner import NPUModelRunner as Runner
    from vllm_ascend.attention.dsa_v41 import (
        AscendDSAV41Impl as Impl, DeepseekV41PreparedIndexer as Ready,
    )
    from vllm_ascend.models.deepseek_v41.indexer import DeepseekV41Indexer as Indexer

    if getattr(Impl, '_lx_ix_installed', False):
        raise RuntimeError('已有索引接管，切换模式前请重启专用进程')
    torch.ops.load_library(str(Path(__file__).resolve().parent / 'project/lib/ix_long.so'))
    load = Runner.load_model
    native = Impl._prepare_indexer_inputs
    weights = {}
    worker._ix_sites = []
    if check:
        stats = worker._ix_stats = torch.zeros((64, 8), device='npu', dtype=torch.int32)
        flag = torch.ones((), device='npu', dtype=torch.int32)
    idx = torch.arange(64, dtype=torch.int32)
    lut = torch.cat([4 * (idx ^ 1), (2 * (idx % 2) - 1).float().view(torch.int32)]).npu()

    @wraps(load)
    @torch.inference_mode()
    def loaded(r, *a, **kw):
        result = load(r, *a, **kw)
        for module in r.model.modules():
            if not isinstance(module, Indexer):
                continue
            lin = module.wq_b
            assert module.fused_prologue_qw is None and module.packed_cache_ops is None
            assert (module.n_heads, module.width, module.rope_width) == (32, 128, 64)
            assert lin.bias is None and module.weights_proj.bias is None
            assert abs(module.weights_scale - 1. / 64) < 1.e-12
            hw = module.weights_proj.weight
            assert hw.shape == (32, 5120) and hw.is_contiguous() and hw.dtype == torch.bfloat16
            assert npu.get_npu_format(hw) in (0, 2)
            ws = lin.weight_scale.reshape(-1).contiguous()
            w = lin.weight
            assert w.shape == (1280, 4096) and w.dtype == torch.int8
            assert ws.shape == (4096,) and ws.dtype == torch.bfloat16
            kn = w if npu.get_npu_format(w) in (0, 2) else npu.npu_format_cast(w, 2)
            nd = kn.t().contiguous()
            value = nd.view(8, 2, 256, 40, 32).transpose(2, 3).contiguous().view(8, -1)
            weights[id(module)] = (value, ws, hw)
        assert len(weights) == len(LAYERS)
        return result

    @wraps(native)
    def prepare(self, attn, x, qr, cos, sin):
        n = x.shape[0]
        if not (self.role.has_long_context and self.role.is_index_source and n in ROWS
                and torch.npu.is_current_stream_capturing()):
            return native(self, attn, x, qr, cos, sin)
        mod = attn.indexer
        w, ws, hw = weights[id(mod)]
        assert not self.use_deepselect_indexer
        qi, sx = npu.npu_dynamic_quant(qr)
        got = torch.ops.lxr_ix_long.run(qi, sx, w, ws, cos, sin, lut, x, hw, 2, check)
        i = len(worker._ix_sites)
        worker._ix_sites.append([n, int(self.role.layer_idx)])
        if check:
            ref = native(self, attn, x, qr, cos, sin)
            raw = mod._output(mod.weights_proj, x)
            ii, ss = mod.quantize_query(ref.query)
            expected = (ii, ss, ref.weights.to(torch.float16), ref.query, raw)
            col = [flag]
            for x0, y0 in zip(got, expected, strict=True):
                assert x0.dtype == y0.dtype and x0.shape == y0.shape
                dt = torch.int8 if x0.element_size() == 1 else torch.int16
                col.append((x0.contiguous().view(dt) != y0.contiguous().view(dt)).sum().int())
            col.append((~torch.isfinite(got[1])).sum().int())
            stats[i, :8].add_(torch.stack([*col, flag]))
            return ref
        return Ready(query=got[0], weights=got[2], quantized_query=got[0], query_scale=got[1])

    Runner.load_model = loaded
    Impl._prepare_indexer_inputs = prepare
    Impl._lx_ix_installed = True


def read_counts(worker):
    """仅允许在校验进程中、两批请求之间读取及清零。"""
    import torch
    with torch.inference_mode():
        torch.npu.synchronize()
        values = worker._ix_stats[:len(worker._ix_sites)].cpu().tolist()
        worker._ix_stats.zero_()
        torch.npu.synchronize()
        return verify_counts(worker._ix_sites, values)
