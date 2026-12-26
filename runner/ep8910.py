"""Optional EP8 W4A8 local routed computation for the 0.35 AllGather path.

The original communication method remains in charge of prepare and finalize.
There is no collective, host-side route selection or shared MLP in this module.
"""
from functools import wraps
import os
from pathlib import Path
from types import SimpleNamespace

import torch
import torch_npu as n

# Local experts -> token count, top-k, W1/W2 column blocks, schedules, sum splits.
_modes = {48: (6, 6, 128, 512, 6, 4, 4), 16: (5, 3, 192, 256, 6, 2, 4)}
_validated = {}
_seen = set()
_graphs = set()
_core_plan = None
_overlap = False


def coverage():
    result = {}
    for e in _modes:
        layers = {key for key, entry in _validated.items() if entry[0] == e}
        ranks = {_validated[key][1] for key in layers}
        result['target' if e == 48 else 'draft'] = dict(
            validated=len(layers), seen=len(layers & _seen), captured=len(layers & _graphs),
            owners=sorted(ranks))
    return result


def _layout(layer, e):
    dev = layer.w13_weight.device
    if dev.type != 'npu':
        return False
    for name, dtype, dims in (
        ('w13_weight', torch.int32, (e, 5120, 576)),
        ('w2_weight', torch.int32, (e, 2304, 640)),
        ('w13_weight_scale', torch.int64, (e, 4608)),
        ('w2_weight_scale', torch.int64, (e, 1, 5120)),
        ('w13_scale_bias', torch.float32, (e, 4608)),
        ('w2_scale_bias', torch.float32, (e, 5120)),
    ):
        w = getattr(layer, name, None)
        if (not isinstance(w, torch.Tensor) or w.shape != dims or w.dtype != dtype or
                w.device != dev or not w.is_contiguous() or w.data_ptr() % 32):
            return False
        if name.endswith('_weight') and n.get_npu_format(w) != 29:
            return False
    return True


def _run(layer, x, ids, p, e, rank, record):
    ops = torch.ops.lxr_ep8
    _, _, up, down, u, d, split = _modes[e]
    first = record()
    mid, sm, idx, tags = ops.up(x, ids, layer.w13_weight, layer.w13_weight_scale,
                                layer.w13_scale_bias, rank * e, up, u)
    second = record()
    raw = ops.down(mid, tags, layer.w2_weight, layer.w2_weight_scale, down, d)
    third = record()
    args=(raw,layer.w2_scale_bias,sm,idx,tags,p,split)
    if _overlap and torch.npu.is_current_stream_capturing():
        import share8
        branch=share8._overlap
        result=ops.combine(*args,branch.join(layer,x))
        branch.combined=result
    else:
        result=ops.combine(*args)
        if _overlap and id(layer) not in _validated:
            # Exercise the merged epilogue with independent BF16 values for
            # every layer and all three owner patterns before capture.
            fused=ops.combine(*args,x)
            if not torch.equal(fused.cpu(),(result+x).cpu()):
                raise RuntimeError('EP8 routed plus shared BF16 validation failed')
    return result, first, second, third


@torch.inference_mode()
def validate(method, layer):
    w = getattr(layer, 'w13_weight', None)
    if w is None or w.ndim != 3 or w.size(0) not in _modes:
        return
    e = w.size(0)
    if not _layout(layer, e):
        raise RuntimeError('Unexpected EP8 W4A8 expert shape, format or scale')
    if torch.npu.is_current_stream_capturing():
        raise RuntimeError('Validate local expert weights before graph capture')
    cfg = layer.moe_config
    rank = cfg.ep_rank
    t, k = _modes[e][:2]
    if (not 0 <= rank < 8 or (cfg.ep_size, cfg.tp_size, cfg.num_experts, cfg.num_local_experts,
                              cfg.experts_per_token) != (8, 1, e*8, e, k)):
        raise RuntimeError('EP8 requires eight ranks and full local experts')
    first = rank * e
    owner = layer.ascend_expert_map
    expected = torch.full((8*e,), -1, dtype=torch.int32, device='cpu')
    expected[first:first+e] = torch.arange(e, dtype=torch.int32, device='cpu')
    if owner is None or owner.device != w.device or not torch.equal(owner.cpu(), expected):
        raise RuntimeError('EP8 needs contiguous expert IDs without redundancy or rebalancing')
    gen = torch.Generator(device=w.device).manual_seed(6100 + len(_validated))
    ctx = SimpleNamespace(layer=layer, group_list_type=1)
    for scenario in ('all', 'mixed', 'empty'):
        pos = torch.arange(t*k, dtype=torch.int32, device=w.device).view(t, k)
        if scenario == 'all':
            ids = first + (pos * (e - 1)) % e
        elif scenario == 'mixed':
            ids = torch.where(pos % k == 0, pos % 2 + first, (pos + first + e) % (8*e))
        else:
            ids = (first + e + pos) % (8*e)
        x = torch.randn(t, 5120, generator=gen, device=w.device, dtype=torch.float32).bfloat16()
        p = torch.rand(t, k, generator=gen, device=w.device, dtype=torch.float32)
        p = p / p.sum(1, keepdim=True)
        q, idx, ctx.group_list, sx = n.npu_moe_init_routing_v2(
            x, ids, active_num=t*k, expert_num=e*8, expert_tokens_num_type=1,
            expert_tokens_num_flag=True, active_expert_range=[first, first+e], quant_mode=1)
        mid, sm = torch.ops._C_ascend.grouped_matmul_swiglu_quant_v2(
            x=q, weight=[w], weight_scale=[layer.w13_weight_scale], x_scale=sx,
            group_list=ctx.group_list, weight_assist_matrix=[layer.w13_scale_bias],
            dequant_mode=0, group_list_type=1, swiglu_limit=10.)
        raw = method.apply_gmm2(ctx, mid, sm)
        probs = p * (owner[ids] != -1)
        ref = n.npu_moe_token_unpermute(raw, idx.abs(), probs=probs.bfloat16())
        y = _run(layer, x, ids, p, e, rank, lambda: None)[0]
        if not torch.isfinite(ref).all().item() or not torch.equal(y.cpu(), ref.cpu()):
            raise RuntimeError(f'EP8 W4A8 local validation failed on rank {rank}, E={e}, {scenario}')
    _validated[id(layer)] = (e, rank, owner.data_ptr())


def _eligible(layer, comm, x, ids, weights, e, rank, pointer):
    t, top = _modes[e][:2]
    cfg = layer.moe_config
    owner = layer.ascend_expert_map
    return (owner is not None and owner.data_ptr() == pointer and cfg.ep_rank == rank
            and (cfg.tp_size, cfg.ep_size, cfg.pcp_size, cfg.dp_size) == (1, 8, 1, 1)
            and not cfg.is_sequence_parallel and cfg.swiglu_limit == 10.
            and comm.token_dispatcher.top_k == top and comm.token_dispatcher.num_experts_local == e
            and comm.token_dispatcher.lora_context is None and layer.router.eplb_state is None
            and not layer.global_redundant_expert_num and not layer.apply_router_weight_on_input
            and layer.ascend_pertoken_scale is None and layer.ascend_mc2_mask is None
            and x.shape == (t, 5120) and x.dtype == torch.bfloat16 and x.is_contiguous()
            and x.device == layer.w13_weight.device and x.data_ptr() % 32 == 0
            and ids is not None and weights is not None and ids.shape == weights.shape == (t, top)
            and ids.dtype in (torch.int32, torch.int64) and weights.dtype in (torch.bfloat16, torch.float32)
            and x.device == ids.device == weights.device)


def _aligned(x):
    return x.contiguous() if x.data_ptr() % 32 == 0 else x.clone(memory_format=torch.contiguous_format)


def install():
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm_ascend.ascend_forward_context import _EXTRA_CTX
    from vllm_ascend.ops.fused_moe.moe_comm_method import AllGatherCommImpl, FusedExpertsResult
    from vllm_ascend.ops.fused_moe.moe_mlp import maybe_record_event
    from vllm_ascend.quantization.methods.w4a8.w4a8 import (
        ASCEND_QUANTIZATION_METHOD, AscendW4A8DynamicFusedMoEMethod as Method)
    orig = Method.apply
    load = Method.process_weights_after_loading
    if getattr(orig, '_lx_ep8', False):
        return
    global _core_plan,_overlap
    _overlap=os.getenv('LX_EP_OVERLAP')=='1'
    binding = 'ep8_op.so'
    request = os.getenv('LX_KERNEL_CORES')
    if request is not None:
        from cores910 import device_topology, ep_plan
        _core_plan = ep_plan(device_topology(torch.npu.current_device()),request)
        if _core_plan['grid'] == 20:
            binding = 'ep20_op.so'
        _modes[48] = (6,6,*_core_plan['target'])
        _modes[16] = (5,3,*_core_plan['draft'])
        print('LX_KERNEL_CORES EP8',_core_plan,flush=True)
    lib = Path(__file__).resolve().parents[1] / 'probes/w4a8' / binding
    torch.ops.load_library(str(lib))

    @wraps(load)
    def prepare(self, layer):
        result = load(self, layer)
        if (self.quant_method == ASCEND_QUANTIZATION_METHOD and self.tp_size == 1
                and not self.use_expert_weight_list and self.is_per_channel_weight):
            validate(self, layer)
        return result

    @wraps(orig)
    def apply(self, layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input):
        data = _validated.get(id(layer))
        comm = _EXTRA_CTX.moe_comm_method
        if not (data and shared_experts is None and shared_experts_input is None
                and type(comm) is AllGatherCommImpl and layer.activation == MoEActivation.SILU
                and self.supports_fused_activation(layer.activation)
                and _eligible(layer, comm, x, topk_ids, topk_weights, *data)):
            return orig(self, layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input)
        ids = _aligned(topk_ids.int())
        p = _aligned(topk_weights.float())
        y, e0, e1, e2 = _run(layer, x, ids, p, data[0], data[1], maybe_record_event)
        _seen.add(id(layer))
        if torch.npu.is_current_stream_capturing():
            _graphs.add(id(layer))
        return FusedExpertsResult(routed_out=y, before_dispatch_evt=e0, before_gmm2_evt=e1,
                                  before_combine_evt=e2, shared_activation_overlap_start_evt=e1,
                                  group_list_type=1)

    apply._lx_ep8 = True
    Method.process_weights_after_loading = prepare
    Method.apply = apply
