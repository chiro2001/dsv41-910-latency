"""Optional T6 and DSpark T5 TP8 ModelSlim W4A8 local routed experts for vLLM-Ascend 0.35.

The caller still selects experts, schedules the shared path, and reduces ranks.
Only dense local routing with the exact decode shape can use these kernels.
"""
from functools import wraps
import os
from pathlib import Path
from types import SimpleNamespace

import torch
import torch_npu as n

# E maps to token count, top-k, then modes selected for each W2 layout.
_shapes = {
    384: (6, 6, {288: (0, 2, 9), 320: (1, 2, 3)}),
    128: (5, 3, {288: (1, 6, 9), 320: (1, 6, 3)}),
}
_validated = {}
_seen = set()
_graphs = set()
_from_gate=None
_overlap=False
_resident_mode=None
_core_plan=None


def coverage(e=384):
    widths = {i: k for i, (count, k) in _validated.items() if count == e}
    return {"validated": len(widths), f"t{_shapes[e][0]}": len(_seen & widths.keys()),
            "captured": len(_graphs & widths.keys()), "widths": sorted(set(widths.values()))}


def _layout(layer, e, k):
    if k not in _shapes[e][2]:
        return False
    dev = layer.w13_weight.device
    if dev.type != 'npu':
        return False
    for name, dtype, dims in (
        ('w13_weight', torch.int32, (e, 5120, 72)),
        ('w2_weight', torch.int32, (e, k, 640)),
        ('w13_weight_scale', torch.int64, (e, 576)),
        ('w2_weight_scale', torch.int64, (e, 1, 5120)),
        ('w13_scale_bias', torch.float32, (e, 576)),
        ('w2_scale_bias', torch.float32, (e, 5120)),
    ):
        w = getattr(layer, name, None)
        if (not isinstance(w, torch.Tensor) or w.shape != dims or w.dtype != dtype or
                w.device != dev or not w.is_contiguous() or w.data_ptr() % 32):
            return False
        if name.endswith('_weight') and n.get_npu_format(w) != 29:
            return False
    return True


def _run(layer, x, ids, p, e, k, record):
    ops = torch.ops.lxr_nz8 if e == 384 else torch.ops.lxr_nz5
    qmode, umode, dmode = _shapes[e][2][k]
    first = record()
    inputs=_from_gate(x,'routed') if _from_gate is not None else None
    if inputs is not None and (qmode!=1 or e!=384 or k!=320):
        raise ValueError('Unexpected routed input for T6 W4A8 quantization')
    mid, sm = ops.up(x, ids, layer.w13_weight, layer.w13_weight_scale, layer.w13_scale_bias,
                     qmode, umode,*(inputs or ()))
    second = record()
    raw = ops.down(mid, ids, layer.w2_weight, layer.w2_weight_scale, dmode)
    third = record()
    args=(raw,layer.w2_scale_bias,sm,ids,p)
    if _overlap and torch.npu.is_current_stream_capturing():
        import share8
        branch=share8._overlap
        y=ops.combine(*args,branch.join(layer,x))
        branch.combined=y
    else:
        y=ops.combine(*args)
        if _overlap and id(layer) not in _validated:
            joined=ops.combine(*args,x)
            if not torch.equal(joined.cpu(),(y+x).cpu()):
                raise RuntimeError('TP8 combined BF16 result differs')
    return y, first, second, third


@torch.inference_mode()
def validate(method, layer, draft):
    """Two synthetic calls per loaded layer. Run before capture, never on user input."""
    w = getattr(layer, 'w13_weight', None)
    if w is None or w.ndim != 3 or w.shape[1:] != (5120, 72):
        return
    e = w.size(0)
    if e not in _shapes or (e == 128 and not draft):
        return
    t, top, _ = _shapes[e]
    k = layer.w2_weight.shape[1]
    if not _layout(layer, e, k) or bool(getattr(layer, '_lx_w2_pad', False)) != (k == 320):
        raise RuntimeError('Unexpected TP8 W4A8 NZ layout for routed experts')
    if torch.npu.is_current_stream_capturing():
        raise RuntimeError('Validate NZ weights before graph capture')
    gen = torch.Generator(device=w.device).manual_seed(8200 + len(_validated))
    ctx = SimpleNamespace(layer=layer, group_list_type=1)
    for i in range(2):
        x = torch.randn(t, 5120, generator=gen, device=w.device, dtype=torch.float32).bfloat16()
        if i == 0:
            ids = torch.arange(t*top, dtype=torch.int32, device=w.device).view(t, top) * (e//(t*top)) + 1
        else:
            ids = torch.tensor([[e-1, 0, 15, 83, 41, 8][:top]] * t, device=w.device, dtype=torch.int32)
        prob = torch.rand(t, top, generator=gen, device=w.device, dtype=torch.float32)
        prob = prob / prob.sum(1, keepdim=True)
        q, idx, ctx.group_list, sx = n.npu_moe_init_routing_v2(
            x, ids, active_num=t*top, expert_num=e, expert_tokens_num_type=1,
            expert_tokens_num_flag=True, active_expert_range=[0, e], quant_mode=1)
        mid, sm = torch.ops._C_ascend.grouped_matmul_swiglu_quant_v2(
            x=q, weight=[w], weight_scale=[layer.w13_weight_scale], x_scale=sx,
            group_list=ctx.group_list, weight_assist_matrix=[layer.w13_scale_bias],
            dequant_mode=0, group_list_type=1, swiglu_limit=10.)
        raw = method.apply_gmm2(ctx, mid, sm)
        ref = n.npu_moe_token_unpermute(raw, idx.abs(), probs=prob.bfloat16())
        y = _run(layer, x, ids, prob, e, k, lambda: None)[0]
        if not torch.isfinite(ref).all().item() or not torch.equal(y.cpu(), ref.cpu()):
            raise RuntimeError(f'TP8 W4A8 NZ routed validation failed for E={e}, K={k}, case={i}')
    _validated[id(layer)] = (e, k)


def _eligible(method, layer, x, weights, ids, comm, e):
    t, top, _ = _shapes[e]
    cfg = layer.moe_config
    return (method.tp_size == 8 and method.is_per_channel_weight and not method.use_expert_weight_list
            and (cfg.tp_size, cfg.ep_size, cfg.pcp_size, cfg.dp_size) == (8, 1, 1, 1)
            and not cfg.is_sequence_parallel and cfg.swiglu_limit == 10.
            and comm.token_dispatcher.top_k == top and comm.token_dispatcher.num_experts_local == e
            and comm.token_dispatcher.lora_context is None
            and layer.router.eplb_state is None and layer.ascend_expert_map is None
            and not layer.global_redundant_expert_num and not layer.apply_router_weight_on_input
            and layer.ascend_pertoken_scale is None and layer.ascend_mc2_mask is None
            and x.shape == (t, 5120) and x.dtype == torch.bfloat16 and x.is_contiguous()
            and x.device == layer.w13_weight.device and x.data_ptr() % 32 == 0
            and ids is not None and weights is not None and ids.shape == weights.shape == (t, top)
            and ids.dtype in (torch.int32, torch.int64) and weights.dtype in (torch.bfloat16, torch.float32)
            and x.device == ids.device == weights.device and method.supports_fused_activation(layer.activation))


def _aligned(t):
    return t.contiguous() if t.data_ptr() % 32 == 0 else t.clone(memory_format=torch.contiguous_format)


def install(draft=False):
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm_ascend.ascend_forward_context import _EXTRA_CTX
    from vllm_ascend.ops.fused_moe.moe_comm_method import AllGatherCommImpl, FusedExpertsResult
    from vllm_ascend.ops.fused_moe.moe_mlp import maybe_record_event
    from vllm_ascend.quantization.methods.w4a8.w4a8 import (
        ASCEND_QUANTIZATION_METHOD, AscendW4A8DynamicFusedMoEMethod as Method)

    orig = Method.apply
    load = Method.process_weights_after_loading
    if getattr(orig, '_lx_nz', False):
        if orig._lx_draft != draft:
            raise RuntimeError('NZ options cannot change after worker initialization')
        return
    libs = Path(__file__).resolve().parents[1] / 'probes/w4a8'
    probe = os.getenv('LX_SHARD_RESIDENT') == '1'
    if probe and (os.getenv('LX_SHARD8') != '1' or not draft or os.getenv('LX_TP8_W2_PAD') != '1'):
        raise RuntimeError('The resident probe requires dummy TP8, K320 and T5')
    if os.getenv('LX_REUSE') == '1':
        if os.getenv('DSV41_REAL_BENCH')!='1' or not draft or os.getenv('LX_TP8_W2_PAD')!='1':
            raise RuntimeError('The resident T6 worker requires the TP8 K320 benchmark and T5')
        probe=True
    global _core_plan, _resident_mode, _overlap
    _overlap=os.getenv('LX_TP_OVERLAP')=='1'
    binding = 'nz8_resident_op.so' if probe else 'nz8_op.so'
    request = os.getenv('LX_KERNEL_CORES')
    if _overlap and (not draft or request is None or os.getenv('LX_DUAL_MODE')!=('6' if os.getenv('LX_TAIL')=='1' else '4')
                     or os.getenv('LX_SHARE_ADD')!='1'):
        raise RuntimeError('TP8 overlap needs the dual quantizer, K320, core plan and fused add')
    if request is not None:
        if not probe or os.getenv('LX_REUSE') != '1':
            raise RuntimeError('The expert grid selection requires the K320 reuse profile')
        from cores910 import device_topology, expert_plan
        _core_plan = expert_plan(device_topology(torch.npu.current_device()),request,overlap=_overlap)
        if _core_plan['grid'] == 20:
            binding = 'nz8_core20_op.so'
        elif _overlap:
            binding = 'nz8_side6_op.so'
        print('LX_KERNEL_CORES', _core_plan, flush=True)
    torch.ops.load_library(str(libs / binding))
    if probe:
        _resident_mode=_core_plan['w1_mode'] if _core_plan else 12
    if draft:
        torch.ops.load_library(str(libs / 'nz5_op.so'))

    @wraps(load)
    def prepare(self, layer):
        result = load(self, layer)
        if (self.quant_method == ASCEND_QUANTIZATION_METHOD and self.tp_size == 8
                and not self.use_expert_weight_list and self.is_per_channel_weight):
            validate(self, layer, draft)
        return result

    @wraps(orig)
    def apply(self, layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input):
        e, k = _validated.get(id(layer), (None, None))
        comm = _EXTRA_CTX.moe_comm_method
        if not (k and shared_experts is None and shared_experts_input is None
                and type(comm) is AllGatherCommImpl and layer.activation == MoEActivation.SILU
                and _eligible(self, layer, x, topk_weights, topk_ids, comm, e)):
            return orig(self, layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input)
        ids = _aligned(topk_ids.int())
        p = _aligned(topk_weights.float())
        y, e0, e1, e2 = _run(layer, x, ids, p, e, k, maybe_record_event)
        _seen.add(id(layer))
        if torch.npu.is_current_stream_capturing():
            _graphs.add(id(layer))
        return FusedExpertsResult(routed_out=y, before_dispatch_evt=e0, before_gmm2_evt=e1,
                                  before_combine_evt=e2, shared_activation_overlap_start_evt=e1,
                                  group_list_type=1)

    apply._lx_nz = True
    apply._lx_draft = draft
    Method.process_weights_after_loading = prepare
    Method.apply = apply
