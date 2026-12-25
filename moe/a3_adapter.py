"""DSv4.1 W4A8 exact decode path with A3 dispatch and tail kernels.

Build once with bash moe/a3_build.sh, then set LX_PATCH=moe.a3_adapter.
Use LX_A3_STAGE=both (default), dispatch, combine or native for ablations.
This hook is independent of moe.adapter and moe.ep2 and uses TP1/2, EP1.
"""
from __future__ import annotations

import functools
import json
import os
from pathlib import Path


def load_kernels():
    import torch
    if not hasattr(torch.ops.lx_a3_moe, "dispatch"):
        torch.ops.load_library(str(Path(__file__).resolve().parent/"a3build"/"liblx_a3_moe.so"))


def run(m, x, stage="both"):
    """For a bound worker layer or a FastMoE with identical layout."""
    import torch
    import torch_npu as n
    from .fast_moe import _gmm

    here = torch.npu.current_stream()
    if m.stream is not None:
        m.stream.wait_stream(here)
        with torch.npu.stream(m.stream):
            shared = m.shared(*n.npu_dynamic_quant(x))
    p, ids = m.route(x)
    direct = (getattr(m, "direct", False) and stage in ("both", "dispatch")
              and m.sparse is not None and m.sparse[0] == "both")
    if stage in ("both", "dispatch"):
        q, idx, groups, scales = torch.ops.lx_a3_moe.dispatch(x, ids, 0, m.e, direct)
    else:
        q, idx, groups, scales = n.npu_moe_init_routing_v2(
            x, ids, active_num=ids.numel(), expert_num=m.e,
            expert_tokens_num_type=1, expert_tokens_num_flag=True,
            active_expert_range=[0, m.e], quant_mode=1)
    if getattr(m, "sparse", None) is not None:
        from .a3_sparse import run as sparse_run
        down = sparse_run(m, q, ids, idx, groups, scales, direct)
    else:
        a, ts = m.up(q, scales, groups)
        down = _gmm(a, ts, groups, m.w2)
    if stage not in ("both", "combine"):
        routed = n.npu_moe_token_unpermute(down, idx.abs(), probs=p.bfloat16())
    if m.stream is None:
        shared = m.shared(*n.npu_dynamic_quant(x))
    else:
        here.wait_stream(m.stream)
    if stage in ("both", "combine"):
        return torch.ops.lx_a3_moe.combine(down, idx, p, shared)
    if hasattr(m, "runner"):
        return m.runner._maybe_fused_muls_add(shared, routed)
    return routed+shared


def install():
    import torch
    from vllm.distributed import tensor_model_parallel_all_reduce
    from vllm_ascend.ascend_config import get_ascend_config
    from vllm_ascend.ascend_forward_context import _EXTRA_CTX
    from vllm_ascend.models.deepseek_v41.model import DeepseekV41MoE
    from .fast_moe import FastMoE, _shared_stream
    from .ep2 import _direct, _NAMES, _SIZES
    from .a3_sparse import bind

    original = DeepseekV41MoE.forward
    if getattr(original, "_lx_a3", False):
        return
    if getattr(original, "_lx_fast_moe", False) or getattr(original, "_lx_ep2", False):
        raise ValueError("Only one MoE hook may be installed")
    stage = os.getenv("LX_A3_STAGE", "both")
    if stage not in ("both", "native", "dispatch", "combine"):
        raise ValueError("LX_A3_STAGE must be both, native, dispatch, or combine")
    if stage != "native":
        load_kernels()
    sparse = bind(os.getenv("LX_A3_SPARSE", "0"), os.getenv("LX_A3_TILE", "256"))
    direct = os.getenv("LX_A3_DIRECT", "0") == "1"
    overlap = os.getenv("LX_MOE_OVERLAP", "1") == "1"
    target_only = os.getenv("LX_MOE_TARGET_ONLY", "0") == "1"
    check = os.getenv("LX_MOE_CHECK", "0")
    stream = _shared_stream(torch.npu.current_device()) if overlap else None
    allow = not get_ascend_config().enable_force_eplb
    seen, checked = set(), set()

    def report(**info):
        print("LX_A3", json.dumps(info), flush=True)

    class Bound(FastMoE):
        def __init__(self, layer):
            self.runner = layer.experts
            self.e, self.k = layer.n_routed_experts, self.runner.router.top_k
            self.fused = self.fused_shared = True
            self.stream = stream
            self.tuned_weights = None
            self.sparse = sparse
            self.direct = direct
            r = self.runner.routed_experts
            self.w13, self.w2 = _direct(tuple(getattr(r, name) for name in _NAMES))
            up, down = layer.shared_experts.gate_up_proj, layer.shared_experts.down_proj
            self.s13 = (up.weight, up.weight_scale)
            self.s2 = (down.weight, down.weight_scale)
            self.s13_fp = up.weight_scale_fp32

        def route(self, x):
            logits = self.runner._compute_router_logits(x, x)
            p, ids = self.runner.routed_experts._select_experts(
                hidden_states=x, router_logits=logits, enable_force_load_balance=False, input_ids=None)
            return p.float().contiguous(), ids.int().contiguous()

    def eligible(layer, rows):
        runner = layer.experts
        cfg = runner.moe_config
        router, shared = runner.router, layer.shared_experts
        e, tp = layer.n_routed_experts, layer.tp_size
        if not (tp in (1, 2) and cfg.ep_size == cfg.dp_size == cfg.pcp_size == 1
                and cfg.tp_size == tp and not layer.is_sequence_parallel
                and e in _SIZES and (rows, router.top_k) in ((6, 6), (5, 3))
                and not layer.enable_eplb and not layer.n_redundant_experts and not layer.hash
                and layer.gate.bias_vl is None and layer.gate.tid2eid is None
                and layer.gate.e_score_correction_bias is not None
                and layer.n_shared_experts == 1 and shared is not None
                and layer.swiglu_limit == 10.0 and router.scoring_func == "sqrtsoftplus"
                and router.renormalize and runner.routed_scaling_factor == 1.0
                and runner.routed_output_transform is None and runner.routed_input_transform is None):
            return False
        i = 2304//tp
        r = runner.routed_experts
        up, down = shared.gate_up_proj, shared.down_proj
        return (all(hasattr(r, name) for name in _NAMES)
                and r.w13_weight.dtype == r.w2_weight.dtype == torch.int32
                and r.w13_weight.shape == (e, 5120, 2*i//8)
                and r.w2_weight.shape == (e, i, 5120//8)
                and r.w13_weight_scale.dtype == r.w2_weight_scale.dtype == torch.int64
                and r.w13_weight_scale.numel() == e*2*i and r.w2_weight_scale.numel() == e*5120
                and r.w13_scale_bias.dtype == r.w2_scale_bias.dtype == torch.float32
                and r.w13_scale_bias.shape == (e, 2*i) and r.w2_scale_bias.shape == (e, 5120)
                and up.weight.dtype == down.weight.dtype == torch.int8
                and up.weight.shape == (5120, 2*i) and down.weight.shape == (i, 5120)
                and hasattr(up, "weight_scale_fp32"))

    @functools.wraps(original)
    def forward(self, hidden_states, input_ids=None, already_sequence_parallel=False):
        x = hidden_states
        if not (allow and x.ndim == 2 and x.shape[1] == 5120 and x.shape[0] in (5, 6)
                and (not target_only or x.shape[0] == 6)
                and x.dtype == torch.bfloat16 and x.device.type == "npu" and x.is_contiguous()
                and not already_sequence_parallel and not _EXTRA_CTX.in_profile_run):
            return original(self, x, input_ids, already_sequence_parallel)
        key = (x.shape[0], self.n_routed_experts, self.experts.router.top_k, self.tp_size)
        bound = getattr(self, "_lx_a3_bound", None)
        if bound is None and eligible(self, x.shape[0]):
            bound = self._lx_a3_bound = Bound(self)
        active = bound is not None and (x.shape[0], bound.k) in ((6, 6), (5, 3))
        if key not in seen:
            report(active=active, key=key, stage=stage, sparse=sparse, direct=direct, rank=self.tp_rank,
                   capturing=torch.npu.is_current_stream_capturing(),
                   router_factor=getattr(self.experts.router, "routed_scaling_factor", None),
                   runner_factor=self.experts.routed_scaling_factor)
            seen.add(key)
        if not active:
            return original(self, x, input_ids, already_sequence_parallel)
        y = run(bound, x, stage)
        if self.tp_size == 2:
            y = tensor_model_parallel_all_reduce(y)
        if check in ("1", "strict") and key not in checked and not torch.npu.is_current_stream_capturing():
            ref = original(self, x, input_ids, already_sequence_parallel)
            u, v = (z.detach().cpu().double().flatten() for z in (y, ref))
            equal = torch.equal(u, v)
            report(check=key, rank=self.tp_rank, identical=equal, mismatch=int((u != v).sum()),
                   rel_l2=((u-v).norm()/v.norm().clamp_min(1e-25)).item(), max_abs=(u-v).abs().max().item())
            checked.add(key)
            if (check == "strict" and not equal) or not bool(u.isfinite().all()):
                raise RuntimeError(f"A3 MoE check failed for {key}")
        return y

    forward._lx_a3 = True
    DeepseekV41MoE.forward = forward
