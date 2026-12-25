"""Worker-local DSv4.1 W4A8 decode specialization for vLLM-Ascend 0.35 on A3."""
from __future__ import annotations

import functools
import json
import os

_SEEN = set()


def _report_once(signature, **details):
    if signature not in _SEEN:
        _SEEN.add(signature)
        print("LX_MOE", json.dumps(details), flush=True)


def install():
    """Patch this worker only. Call after its NPU init and before model loading."""
    import torch
    import torch_npu as n
    from vllm.distributed import tensor_model_parallel_all_reduce
    from vllm_ascend.ascend_forward_context import _EXTRA_CTX
    from vllm_ascend.device.device_op import DeviceOperator
    from vllm_ascend.models.deepseek_v41.model import DeepseekV41MoE
    from .fast_moe import FastMoE, _gmm, _shared_stream, prepare_tuned

    original = DeepseekV41MoE.forward
    if getattr(original, "_lx_fast_moe", False):
        return
    exact = os.getenv("LX_MOE_EXACT","0") == "1"
    overlap = os.getenv("LX_MOE_OVERLAP", "1") == "1"
    combine = os.getenv("LX_MOE_COMBINE", "1") == "1"
    tuned = os.getenv("LX_MOE_TUNED", "0")
    if tuned == "1":
        tuned = "both"
    if tuned not in ("0","up","down","both"):
        raise ValueError("LX_MOE_TUNED must be 0, 1, up, down, or both")
    if exact:
        # Gate-Up tuning adds a BF16 rounding boundary before SwiGLU.
        # Keep the original fused GMM1 and restore the native combine order.
        tuned = "0"
        combine = False
    check = os.getenv("LX_MOE_CHECK", "0") in ("1","strict")
    strict = os.getenv("LX_MOE_CHECK") == "strict"
    stream = _shared_stream(torch.npu.current_device()) if overlap else None

    class BoundMoE(FastMoE):
        """Views of loaded parameters, plus optional transposed caches."""
        def __init__(self, layer, routed, shared, topk):
            self.layer = layer
            self.e, self.k = layer.n_routed_experts, topk
            self.h, self.i = 5120, 2304 // layer.tp_size
            self.fused = self.fused_shared = True
            self.fused_combine = combine
            self.stream = stream
            self.w13 = (routed.w13_weight, routed.w13_weight_scale.view(self.e,1,-1), routed.w13_scale_bias)
            self.w2 = (routed.w2_weight, routed.w2_weight_scale.view(self.e,1,-1), routed.w2_scale_bias)
            up, down = shared.gate_up_proj, shared.down_proj
            self.s13 = (up.weight, up.weight_scale)
            self.s2 = (down.weight, down.weight_scale)
            self.s13_fp = up.weight_scale_fp32
            self.tuned_weights = None
            if tuned != "0":
                packed = getattr(layer,"_lx_tuned_w4",None)
                if packed is None and not torch.npu.is_current_stream_capturing():
                    packed = prepare_tuned(self.w13,self.w2,mode=tuned)
                    layer._lx_tuned_w4 = packed
                self.tuned_weights = packed
                capturing = torch.npu.is_current_stream_capturing()
                _report_once(("tuned",self.e,self.k,self.tuned_weights is not None,capturing),
                             tuned=tuned if self.tuned_weights is not None else "0", experts=self.e, topk=self.k,
                             capturing=capturing)

        def route(self, x):
            layer = self.layer
            logits = layer.experts._compute_router_logits(x, x)
            if exact:
                # Preserve the registered router's score correction, top-k tie
                # breaking, normalization and placement of the routing scale.
                return layer.experts.routed_experts._select_experts(
                    hidden_states=x, router_logits=logits,
                    enable_force_load_balance=False, input_ids=None)
            p, ids, _ = n.npu_moe_gating_top_k(
                logits, k=self.k, bias=layer.gate.e_score_correction_bias,
                group_select_mode=1, renorm=0, norm_type=2, out_flag=False,
                routed_scaling_factor=float(layer.routed_scaling_factor))
            return p, ids

        def exact_forward(self, x):
            # Follow the native ALLGATHER W4A8 dispatch and final rounding
            # boundaries. Only the independent shared branch moves streams.
            here = torch.npu.current_stream()
            if self.stream is not None:
                self.stream.wait_stream(here)
                with torch.npu.stream(self.stream):
                    shared_out = self.shared(*n.npu_dynamic_quant(x))
            p, ids = self.route(x)
            q, idx, grp, xs = n.npu_moe_init_routing_v2(
                x, ids, active_num=ids.numel(), expert_num=self.e,
                expert_tokens_num_type=1, expert_tokens_num_flag=True,
                active_expert_range=[0,self.e], quant_mode=1)
            a, ts = self.up(q, xs, grp)
            down = _gmm(a, ts, grp, self.w2)
            routed_out = DeviceOperator.npu_moe_token_unpermute(
                permuted_tokens=down, sorted_indices=idx, probs=p.to(down.dtype))
            if self.stream is None:
                shared_out = self.shared(*n.npu_dynamic_quant(x))
            else:
                here.wait_stream(self.stream)
            return self.layer.experts._maybe_fused_muls_add(shared_out, routed_out)

    def bind(layer, x):
        runner = layer.experts
        cfg = runner.moe_config
        routed = getattr(runner, "routed_experts", None)
        router = getattr(runner, "router", None)
        topk = getattr(router, "top_k", None)
        shared = layer.shared_experts
        e = layer.n_routed_experts
        key = (x.shape[0], e, topk, layer.tp_size)
        if not (layer.tp_size in (1,2) and cfg.ep_size == 1 and cfg.tp_size == layer.tp_size
                and not layer.is_sequence_parallel and not layer.enable_eplb
                and not layer.n_redundant_experts and not layer.hash
                and e in (8,16,32,64,128,192,384) and (x.shape[0],topk) in ((6,6),(5,3))
                and layer.gate.bias_vl is None and layer.gate.tid2eid is None
                and layer.gate.e_score_correction_bias is not None
                and layer.n_shared_experts == 1 and shared is not None and routed is not None
                and layer.swiglu_limit == 10. and router.scoring_func == "sqrtsoftplus" and router.renormalize):
            _report_once(("config",key), fallback="config", key=key, ep=cfg.ep_size, tp=cfg.tp_size,
                         hash=layer.hash, sp=layer.is_sequence_parallel, vl=layer.gate.bias_vl is not None,
                         router=type(router).__name__)
            return None
        up,down = shared.gate_up_proj,shared.down_proj
        i = 2304 // layer.tp_size
        if not (all(hasattr(routed,name) for name in ("w13_weight","w2_weight","w13_weight_scale","w2_weight_scale",
                                                     "w13_scale_bias","w2_scale_bias"))
                and routed.w13_weight.dtype == routed.w2_weight.dtype == torch.int32
                and routed.w13_weight.shape == (e,5120,2*i//8) and routed.w2_weight.shape == (e,i,5120//8)
                and routed.w13_weight_scale.dtype == routed.w2_weight_scale.dtype == torch.int64
                and routed.w13_weight_scale.numel() == e*2*i and routed.w2_weight_scale.numel() == e*5120
                and up.weight.dtype == down.weight.dtype == torch.int8
                and up.weight.shape == (5120,2*i) and down.weight.shape == (i,5120)
                and hasattr(up,"weight_scale_fp32")):
            _report_once(("weights",key),fallback="weights",key=key,
                         routed=[(name,str(w.dtype),list(w.shape)) for name,w in routed.named_parameters(recurse=False)][:14],
                         shared=[(name,str(w.dtype),list(w.shape)) for name,w in shared.named_parameters()][:12])
            return None
        _report_once(("active",key),active=True,key=key,rank=layer.tp_rank,overlap=overlap,combine=combine,exact=exact,
                     gate=str(layer.gate.weight.dtype),fp32_gate=hasattr(layer.gate,"weight_fp32"),
                     hash=layer.hash,routed_factor=layer.routed_scaling_factor,
                     router_factor=getattr(router,"routed_scaling_factor",None),
                     runner_factor=getattr(runner,"routed_scaling_factor",None))
        return BoundMoE(layer,routed,shared,topk)

    @functools.wraps(original)
    def forward(self,hidden_states,input_ids=None,already_sequence_parallel=False):
        x = hidden_states
        if _EXTRA_CTX.in_profile_run:
            return original(self,x,input_ids,already_sequence_parallel)
        if not (x.ndim == 2 and x.shape[0] in (5,6) and x.shape[1] == 5120 and
                x.dtype == torch.bfloat16 and x.device.type == "npu" and
                x.is_contiguous() and not already_sequence_parallel):
            return original(self,x,input_ids,already_sequence_parallel)
        moe = bind(self,x)
        if moe is None:
            return original(self,x,input_ids,already_sequence_parallel)
        y = moe.exact_forward(x) if exact else moe(x)
        if self.tp_size > 1:
            y = tensor_model_parallel_all_reduce(y)
        tag = ("check",moe.e,moe.k,self.tp_rank)
        if check and tag not in _SEEN and not torch.npu.is_current_stream_capturing():
            ref = original(self,x,input_ids,already_sequence_parallel)
            u = y.detach().cpu().double().flatten()
            v = ref.detach().cpu().double().flatten()
            _report_once(tag,check=True,experts=moe.e,topk=moe.k,rank=self.tp_rank,
                         ref_norm=v.norm().item(),out_norm=u.norm().item(),
                         rel_l2=((u-v).norm()/v.norm().clamp_min(1e-25)).item(),
                         cos=torch.nn.functional.cosine_similarity(u,v,dim=0,eps=1e-30).item(),
                         max_abs=(u-v).abs().max().item(),
                         mismatch=int((u != v).sum()), identical=torch.equal(u,v))
            if strict and not torch.equal(u,v):
                raise RuntimeError(f"MoE failed exact check for E={moe.e} K={moe.k}")
        return y

    forward._lx_fast_moe=True
    DeepseekV41MoE.forward=forward
