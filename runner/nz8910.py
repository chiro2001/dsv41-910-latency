"""Optional T6 TP8 ModelSlim W4A8 local routed experts for vLLM-Ascend 0.35.

The caller still selects experts, schedules the shared path, and reduces ranks.
Only dense local routing with the exact decode shape can use these kernels.
"""
from functools import wraps
from pathlib import Path
from types import SimpleNamespace

import torch
import torch_npu as n

_modes = {288: (0, 2, 9), 320: (1, 2, 3)}
_validated = {}
_seen = set()
_graphs = set()


def coverage():
    return dict(validated=len(_validated), t6=len(_seen), captured=len(_graphs),
                widths=sorted(set(_validated.values())))


def _layout(layer, k):
    if k not in _modes:
        return False
    dev = layer.w13_weight.device
    if dev.type != 'npu':
        return False
    for name, dtype, dims in (
        ('w13_weight', torch.int32, (384, 5120, 72)),
        ('w2_weight', torch.int32, (384, k, 640)),
        ('w13_weight_scale', torch.int64, (384, 576)),
        ('w2_weight_scale', torch.int64, (384, 1, 5120)),
        ('w13_scale_bias', torch.float32, (384, 576)),
        ('w2_scale_bias', torch.float32, (384, 5120)),
    ):
        w = getattr(layer, name, None)
        if (not isinstance(w, torch.Tensor) or w.shape != dims or w.dtype != dtype or
                w.device != dev or not w.is_contiguous() or w.data_ptr() % 32):
            return False
        if name.endswith('_weight') and n.get_npu_format(w) != 29:
            return False
    return True


def _run(layer, x, ids, p, k, record):
    ops = torch.ops.lxr_nz8
    qmode, umode, dmode = _modes[k]
    first = record()
    mid, sm = ops.up(x, ids, layer.w13_weight, layer.w13_weight_scale, layer.w13_scale_bias,
                     qmode, umode)
    second = record()
    raw = ops.down(mid, ids, layer.w2_weight, layer.w2_weight_scale, dmode)
    third = record()
    y = ops.combine(raw, layer.w2_scale_bias, sm, ids, p)
    return y, first, second, third


@torch.inference_mode()
def validate(method, layer):
    """Two synthetic calls per loaded layer. Run before capture, never on user input."""
    w = getattr(layer, 'w13_weight', None)
    if w is None or w.shape != (384, 5120, 72):
        return
    k = layer.w2_weight.shape[1]
    if not _layout(layer, k) or bool(getattr(layer, '_lx_w2_pad', False)) != (k == 320):
        raise RuntimeError('Unexpected TP8 W4A8 NZ layout for routed experts')
    if torch.npu.is_current_stream_capturing():
        raise RuntimeError('Validate NZ weights before graph capture')
    gen = torch.Generator(device=w.device).manual_seed(8200 + len(_validated))
    ctx = SimpleNamespace(layer=layer, group_list_type=1)
    for i in range(2):
        x = torch.randn(6, 5120, generator=gen, device=w.device).bfloat16()
        if i == 0:
            ids = torch.arange(36, dtype=torch.int32, device=w.device).view(6, 6) * 10 + 1
        else:
            ids = torch.tensor([[383, 0, 15, 318, 161, 8]] * 6, device=w.device, dtype=torch.int32)
        prob = torch.rand(6, 6, generator=gen, device=w.device)
        prob = prob / prob.sum(1, keepdim=True)
        q, idx, ctx.group_list, sx = n.npu_moe_init_routing_v2(
            x, ids, active_num=36, expert_num=384, expert_tokens_num_type=1,
            expert_tokens_num_flag=True, active_expert_range=[0, 384], quant_mode=1)
        mid, sm = torch.ops._C_ascend.grouped_matmul_swiglu_quant_v2(
            x=q, weight=[w], weight_scale=[layer.w13_weight_scale], x_scale=sx,
            group_list=ctx.group_list, weight_assist_matrix=[layer.w13_scale_bias],
            dequant_mode=0, group_list_type=1, swiglu_limit=10.)
        raw = method.apply_gmm2(ctx, mid, sm)
        ref = n.npu_moe_token_unpermute(raw, idx.abs(), probs=prob.bfloat16())
        y = _run(layer, x, ids, prob, k, lambda: None)[0]
        if not torch.isfinite(ref).all().item() or not torch.equal(y.cpu(), ref.cpu()):
            raise RuntimeError(f'TP8 W4A8 NZ routed validation failed for K={k}, case={i}')
    _validated[id(layer)] = k


def _eligible(method, layer, x, weights, ids, comm):
    cfg = layer.moe_config
    return (method.tp_size == 8 and method.is_per_channel_weight and not method.use_expert_weight_list
            and (cfg.tp_size, cfg.ep_size, cfg.pcp_size, cfg.dp_size) == (8, 1, 1, 1)
            and not cfg.is_sequence_parallel and cfg.swiglu_limit == 10.
            and comm.token_dispatcher.top_k == 6 and comm.token_dispatcher.num_experts_local == 384
            and comm.token_dispatcher.lora_context is None
            and layer.router.eplb_state is None and layer.ascend_expert_map is None
            and not layer.global_redundant_expert_num and not layer.apply_router_weight_on_input
            and layer.ascend_pertoken_scale is None and layer.ascend_mc2_mask is None
            and x.shape == (6, 5120) and x.dtype == torch.bfloat16 and x.is_contiguous()
            and x.device == layer.w13_weight.device and x.data_ptr() % 32 == 0
            and ids is not None and weights is not None and ids.shape == weights.shape == (6, 6)
            and ids.dtype in (torch.int32, torch.int64) and weights.dtype in (torch.bfloat16, torch.float32)
            and x.device == ids.device == weights.device and method.supports_fused_activation(layer.activation))


def _aligned(t):
    return t.contiguous() if t.data_ptr() % 32 == 0 else t.clone(memory_format=torch.contiguous_format)


def install():
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm_ascend.ascend_forward_context import _EXTRA_CTX
    from vllm_ascend.ops.fused_moe.moe_comm_method import AllGatherCommImpl, FusedExpertsResult
    from vllm_ascend.ops.fused_moe.moe_mlp import maybe_record_event
    from vllm_ascend.quantization.methods.w4a8.w4a8 import (
        ASCEND_QUANTIZATION_METHOD, AscendW4A8DynamicFusedMoEMethod as Method)

    orig = Method.apply
    load = Method.process_weights_after_loading
    if getattr(orig, '_lx_nz', False):
        return
    torch.ops.load_library(str(Path(__file__).resolve().parents[1] / 'probes/w4a8/nz8_op.so'))

    @wraps(load)
    def prepare(self, layer):
        result = load(self, layer)
        if (self.quant_method == ASCEND_QUANTIZATION_METHOD and self.tp_size == 8
                and not self.use_expert_weight_list and self.is_per_channel_weight):
            validate(self, layer)
        return result

    @wraps(orig)
    def apply(self, layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input):
        k = _validated.get(id(layer))
        comm = _EXTRA_CTX.moe_comm_method
        if not (k and shared_experts is None and shared_experts_input is None
                and type(comm) is AllGatherCommImpl and layer.activation == MoEActivation.SILU
                and _eligible(self, layer, x, topk_weights, topk_ids, comm)):
            return orig(self, layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input)
        ids = _aligned(topk_ids.int())
        p = _aligned(topk_weights.float())
        y, e0, e1, e2 = _run(layer, x, ids, p, k, maybe_record_event)
        _seen.add(id(layer))
        if torch.npu.is_current_stream_capturing():
            _graphs.add(id(layer))
        return FusedExpertsResult(routed_out=y, before_dispatch_evt=e0, before_gmm2_evt=e1,
                                  before_combine_evt=e2, shared_activation_overlap_start_evt=e1,
                                  group_list_type=1)

    apply._lx_nz = True
    Method.process_weights_after_loading = prepare
    Method.apply = apply
