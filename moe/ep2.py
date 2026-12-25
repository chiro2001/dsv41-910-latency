"""Two A3 ranks, replicated tokens and local full-width ModelSlim W4A8 experts.

Worker hook for runner/run.sh with --tp 2 and compile mode 0. Set LX_PATCH to
moe.ep2 (or bank910,moe.ep2 with tied dummy layers). Use --ep to consume EP2
weights directly. Without --ep, collect TP halves once after loading and retain
the original weights for native prefill. Activation quantization then spans all
2304 channels per expert, so a TP-only reference may differ numerically.

LX_EP2_CHECK=1 compares the first eager non-profile decode of each shape to
the original module. Use strict to require bitwise equality. LX_MOE_TARGET_ONLY=1
keeps draft native. LX_EP2_COMBINE=0 uses unpermute with invalid rows set to -1.
Set native for vLLM's probability mask, or 1 to test fused finalize with mode 3.
Run ep2.py --cpu-test with TORCH_DEVICE_BACKEND_AUTOLOAD=0 for layout tests.
"""
from __future__ import annotations

import functools
import json
import os

_SIZES = (8, 16, 32, 64, 128, 192, 384)
_NAMES = ("w13_weight", "w13_weight_scale", "w13_scale_bias",
          "w2_weight", "w2_weight_scale", "w2_scale_bias")


def _report(**fields):
    print("LX_EP2", json.dumps(fields), flush=True)


def _gate_up(pair):
    """Merge the two [gate_r, up_r] shards, with no unpacking of INT4."""
    import torch
    gate0, up0 = pair[0].chunk(2, dim=-1)
    gate1, up1 = pair[1].chunk(2, dim=-1)
    return torch.cat((gate0, gate1, up0, up1), dim=-1)


def _down(pair):
    import torch
    return torch.cat((pair[0], pair[1]), dim=1)


def _shard_bytes(source, rank, gather, gate_up, chunk):
    """Bound collective scratch independently of E, using ND packed bytes."""
    import torch
    experts, k, n = source.shape
    local = experts // 2
    shape = (local, k, 2*n) if gate_up else (local, 2*k, n)
    result = torch.empty(shape, device=source.device, dtype=source.dtype)
    # Each rank consumes its own consecutive half of the global expert set.
    # Both ranks make the same collectives, including the unused half.
    for begin in range(0, experts, chunk):
        end = min(begin+chunk, experts)
        a = max(begin, rank*local)
        b = min(end, (rank+1)*local)
        pair = gather(source[begin:end], begin, end)
        if b > a:
            owned = pair[:, a-begin:b-begin]
            dest = result[a-rank*local:b-rank*local]
            dest.copy_(_gate_up(owned) if gate_up else _down(owned))
            del dest, owned
        del pair
    return result


def _merge_meta(up_sc, up_bias, down_sc, down_bias, rank):
    """Gate/up scales follow channels. Down scales replicate, biases add."""
    import torch
    # Compare every expert on both ranks before choosing local experts.
    # Both ranks must take the same path before the next HCCL operation.
    a, b = down_sc.cpu().unbind()
    if not torch.equal(a, b):
        return None
    local = down_sc.size(1) // 2
    sl = slice(rank*local, (rank+1)*local)
    scale13 = _gate_up(up_sc[:, sl]).reshape(local, 1, -1)
    bias13 = _gate_up(up_bias[:, sl]).reshape(local, -1)
    scale2 = down_sc[0, sl].clone().reshape(local, 1, -1)
    bias2 = (down_bias[0, sl]+down_bias[1, sl]).reshape(local, -1)
    return scale13, bias13, scale2, bias2


def _reshard(params, rank):
    """TP2 into EP2. Called eagerly, once per distinct immutable weight bank."""
    import torch
    import torch_npu as n
    from vllm.distributed import tensor_model_parallel_all_gather

    def gather(data, begin=None, end=None):
        # Treat metadata as bits. No casts through floating point for scales.
        words = data.contiguous().view(torch.int32)
        paired = tensor_model_parallel_all_gather(words, dim=0)
        return paired.view(data.dtype).view(2, *data.shape)

    def weight(w, gate_up):
        raw = n.npu_format_cast(w.view(torch.int8), 2)
        result = _shard_bytes(raw, rank, gather, gate_up, chunk=8)
        del raw
        return n.npu_format_cast(result, 29).view(torch.int32).contiguous()

    w13, sc13, b13, w2, sc2, b2 = params
    meta = _merge_meta(gather(sc13), gather(b13), gather(sc2), gather(b2), rank)
    if meta is None:
        return None
    scale13, bias13, scale2, bias2 = meta
    return (weight(w13, True), scale13, bias13), (weight(w2, False), scale2, bias2)


def _invalid(ids, rank, half):
    return ids >= half if rank == 0 else ids < half


def _local_row_idx(idx, invalid):
    # Dropless routing may assign nonlocal rows arbitrary tail positions.
    # A3 unpermute skips indices below 0 before reading the token or scale.
    return idx.masked_fill(invalid.reshape_as(idx), -1)


def _key(layer):
    runner = layer.experts
    return (layer.n_routed_experts, getattr(runner.router, "top_k", None),
            runner.moe_config.tp_size, runner.moe_config.ep_size)


def _eligible(layer, target_only):
    import torch
    e, k, tp, ep = _key(layer)
    runner = layer.experts
    cfg = runner.moe_config
    r = runner.routed_experts
    router = runner.router
    shared = layer.shared_experts
    if not (layer.tp_size == 2 and cfg.dp_size == cfg.pcp_size == 1
            and (tp, ep) in ((1, 2), (2, 1))
            and (ep == 1 or cfg.ep_rank == layer.tp_rank)
            and not layer.is_sequence_parallel and not layer.enable_eplb
            and not layer.n_redundant_experts and not layer.hash
            and e in _SIZES and k in ((6,) if target_only else (3, 6))
            and layer.gate.bias_vl is None and layer.gate.tid2eid is None
            and layer.gate.e_score_correction_bias is not None
            and layer.n_shared_experts == 1 and shared is not None
            and not getattr(r, "mix_placement", False)
            and layer.swiglu_limit == 10.0 and router.scoring_func == "sqrtsoftplus"
            and router.renormalize and all(hasattr(r, name) for name in _NAMES)):
        return False
    up, down = shared.gate_up_proj, shared.down_proj
    count, i = e // ep, 2304 // tp
    return (r.w13_weight.dtype == r.w2_weight.dtype == torch.int32
            and r.w13_weight.shape == (count, 5120, 2*i//8)
            and r.w2_weight.shape == (count, i, 5120//8)
            and r.w13_weight_scale.dtype == r.w2_weight_scale.dtype == torch.int64
            and r.w13_weight_scale.numel() == count*2*i
            and r.w2_weight_scale.numel() == count*5120
            and r.w13_scale_bias.dtype == r.w2_scale_bias.dtype == torch.float32
            and r.w13_scale_bias.shape == (count, 2*i) and r.w2_scale_bias.shape == (count, 5120)
            and up.weight.dtype == down.weight.dtype == torch.int8
            and up.weight.shape == (5120, 2304) and down.weight.shape == (1152, 5120)
            and hasattr(up, "weight_scale_fp32"))


def _linear_map(layer):
    """Validate placement once, off the decode path."""
    import torch
    e = layer.n_routed_experts
    rank = layer.tp_rank
    expert_map = getattr(layer.experts.routed_experts, "ascend_expert_map", None)
    if expert_map is None:
        return False
    expected = torch.full((e,), -1, dtype=torch.int32, device="cpu")
    expected[rank*(e//2):(rank+1)*(e//2)] = torch.arange(e//2, device="cpu")
    return torch.equal(expected, expert_map.detach().cpu().int())


def _direct(params):
    w13, sc13, b13, w2, sc2, b2 = params
    return ((w13, sc13.view(w13.shape[0], 1, -1), b13),
            (w2, sc2.view(w2.shape[0], 1, -1), b2))


def install():
    """Worker hook. No token all-gather, scatter or all-to-all in the decode graph."""
    import torch
    import torch_npu as n
    from vllm.config import get_current_vllm_config
    from vllm.distributed import tensor_model_parallel_all_reduce
    from vllm_ascend.ascend_config import get_ascend_config
    from vllm_ascend.ascend_forward_context import _EXTRA_CTX
    from vllm_ascend.device.device_op import DeviceOperator
    from vllm_ascend.models.deepseek_v41.model import DeepseekV41MoE
    from vllm_ascend.worker.v2.model_runner import NPUModelRunner
    from .fast_moe import FastMoE, _gmm, _shared_stream

    original = DeepseekV41MoE.forward
    load_model = NPUModelRunner.load_model
    if getattr(original, "_lx_ep2", False):
        return
    if getattr(original, "_lx_fast_moe", False):
        raise ValueError("Use moe.ep2 alone, without moe.adapter")
    cfg = get_current_vllm_config()
    pc = cfg.parallel_config
    if (pc.tensor_parallel_size != 2 or pc.data_parallel_size != 1
            or pc.expert_placement_strategy != "linear"
            or get_ascend_config().enable_force_eplb
            or cfg.lora_config is not None):
        _report(fallback="parallel_config_or_lora")
        return
    target_only = os.getenv("LX_MOE_TARGET_ONLY", "0") == "1"
    overlap = os.getenv("LX_MOE_OVERLAP", "1") == "1"
    combine = os.getenv("LX_EP2_COMBINE", "0")
    check = os.getenv("LX_EP2_CHECK", os.getenv("LX_MOE_CHECK", "0"))
    if combine not in ("native", "0", "1"):
        raise ValueError("LX_EP2_COMBINE must be native, 0 or 1")
    if check not in ("strict", "0", "1"):
        raise ValueError("LX_EP2_CHECK must be strict, 0 or 1")
    stream = _shared_stream(torch.npu.current_device()) if overlap else None
    activated, checked = set(), set()

    class LocalMoE(FastMoE):
        def __init__(self, layer, weights):
            self.runner = layer.experts
            self.e, self.k, _, _ = _key(layer)
            self.rows = 6 if self.k == 6 else 5
            self.rank = layer.tp_rank
            self.lo = self.rank*(self.e//2)
            self.hi = self.lo+self.e//2
            self.fused = self.fused_shared = True
            self.tuned_weights = None
            self.stream = stream
            self.w13, self.w2 = weights
            up = layer.shared_experts.gate_up_proj
            down = layer.shared_experts.down_proj
            self.s13 = (up.weight, up.weight_scale)
            self.s2 = (down.weight, down.weight_scale)
            self.s13_fp = up.weight_scale_fp32
            self.finalize = combine == "1" and self.runner.routed_scaling_factor == 1.0

        def route(self, x):
            return self.runner.routed_experts._select_experts(
                hidden_states=x, router_logits=self.runner._compute_router_logits(x, x),
                enable_force_load_balance=False, input_ids=None)

        def __call__(self, x):
            here = torch.npu.current_stream()
            if self.stream is not None:
                self.stream.wait_stream(here)
                with torch.npu.stream(self.stream):
                    shared = self.shared(*n.npu_dynamic_quant(x))
            p, ids = self.route(x)
            q, idx, grp, xs = n.npu_moe_init_routing_v2(
                x, ids, active_num=ids.numel(), expert_num=self.e,
                expert_tokens_num_type=1, expert_tokens_num_flag=True,
                active_expert_range=[self.lo, self.hi], quant_mode=1)
            # Group counts are local. All ranks keep the global top-k weights.
            a, ts = self.up(q, xs, grp)
            down = _gmm(a, ts, grp, self.w2)
            invalid = _invalid(ids, self.rank, self.e//2)
            if combine == "native":
                routed = DeviceOperator.npu_moe_token_unpermute(
                    permuted_tokens=down, sorted_indices=idx,
                    probs=p.masked_fill(invalid, 0).to(down.dtype))
            else:
                idx = _local_row_idx(idx, invalid)
                probs = p.to(down.dtype)
                if not self.finalize:
                    routed = n.npu_moe_token_unpermute(down, idx, probs=probs)
            if self.stream is None:
                shared = self.shared(*n.npu_dynamic_quant(x))
            else:
                here.wait_stream(self.stream)
            if self.finalize:
                # Mode 3 accepts token-major indices, -1 holes and 3-D rows.
                local = n.npu_moe_finalize_routing(
                    down.unsqueeze(0), shared, None, None, probs, idx, None,
                    drop_pad_mode=3, k=self.k)
            else:
                local = self.runner._maybe_fused_muls_add(shared, routed)
            return tensor_model_parallel_all_reduce(local)

    @functools.wraps(load_model)
    @torch.inference_mode()
    def loaded(worker, *args, **kwargs):
        ret = load_model(worker, *args, **kwargs)
        before = torch.npu.memory_allocated(worker.device)
        # ModelSlim parameters are immutable in this benchmark. Cache distinct
        # banks, never a separate full-width copy for each tied layer.
        banks, bound, reasons = {}, {}, {}
        draft = getattr(getattr(worker, "speculator", None), "model", None)
        for model in (worker.model, draft):
            if model is None:
                continue
            for layer in model.modules():
                if not isinstance(layer, DeepseekV41MoE) or hasattr(layer, "_lx_ep2_bound"):
                    continue
                key = _key(layer)
                if not _eligible(layer, target_only):
                    reasons[str(key)] = "layout_or_config"
                    continue
                r = layer.experts.routed_experts
                params = tuple(getattr(r, name) for name in _NAMES)
                if key[3] == 2:
                    if not _linear_map(layer):
                        reasons[str(key)] = "nonlinear_expert_map"
                        continue
                    weights = _direct(params)
                else:
                    bank = tuple((p.data_ptr(), tuple(p.shape)) for p in params)
                    if bank not in banks:
                        banks[bank] = _reshard(params, layer.tp_rank)
                    weights = banks[bank]
                    if weights is None:
                        reasons[str(key)] = "different_down_scales"
                        continue
                layer._lx_ep2_bound = LocalMoE(layer, weights)
                bound[str(key)] = bound.get(str(key), 0)+1
        added = torch.npu.memory_allocated(worker.device)-before
        worker.model_memory_usage += max(0, added)
        _report(bound=bound, fallback=reasons, banks=len(banks), extra_bytes=added,
                overlap=overlap, combine=combine, target_only=target_only)
        return ret

    @functools.wraps(original)
    def forward(self, hidden_states, input_ids=None, already_sequence_parallel=False):
        x = hidden_states
        moe = getattr(self, "_lx_ep2_bound", None)
        if (moe is None or x.ndim != 2 or x.shape != (moe.rows, 5120)
                or x.dtype != torch.bfloat16 or x.device.type != "npu"
                or not x.is_contiguous() or already_sequence_parallel or _EXTRA_CTX.in_profile_run):
            return original(self, x, input_ids, already_sequence_parallel)
        key = _key(self)
        if key not in activated:
            _report(active=key, rank=moe.rank, local=[moe.lo, moe.hi],
                    graph=torch.npu.is_current_stream_capturing(), finalize=moe.finalize,
                    router_scale=getattr(self.experts.router, "routed_scaling_factor", None),
                    output_scale=self.experts.routed_scaling_factor)
            activated.add(key)
        y = moe(x)
        if check != "0" and key not in checked and not torch.npu.is_current_stream_capturing():
            ref = original(self, x, input_ids, already_sequence_parallel)
            _, ids = moe.route(x)
            ids = ids.detach().cpu()
            u, v = (z.detach().cpu().double().flatten() for z in (y, ref))
            equal = torch.equal(u, v)
            _report(check=key, rank=moe.rank, identical=equal, mismatch=int((u != v).sum()),
                    rel_l2=((u-v).norm()/v.norm().clamp_min(1e-25)).item(),
                    max_abs=(u-v).abs().max().item(),
                    cos=torch.nn.functional.cosine_similarity(u, v, dim=0, eps=1e-30).item(),
                    active_pairs=int((~_invalid(ids, moe.rank, moe.e//2)).sum()),
                    total_pairs=ids.numel(), experts=int(ids.unique().numel()))
            checked.add(key)
            if (check == "strict" and not equal) or not bool(torch.isfinite(u).all()):
                raise RuntimeError(f"EP2 check failed for {key}")
        return y

    forward._lx_ep2 = True
    DeepseekV41MoE.forward = forward
    NPUModelRunner.load_model = loaded


def _cpu_test():
    """Synthetic independent reference for weight and row ownership, CPU only."""
    import torch
    import torch.nn.functional as F
    torch.set_num_threads(4)
    torch.manual_seed(7103)

    def pack(w):
        return (w[..., ::2] & 15) | (w[..., 1::2] << 4)

    def unpack(w):
        return torch.stack(((w << 4) >> 4, w >> 4), dim=-1).flatten(-2)

    def quant(x):
        scale = x.abs().amax(-1, keepdim=True).clamp_min(1e-20)/127.
        return (x/scale).round().clamp(-127, 127), scale

    def matmul(x, w, sc):
        q, s = quant(x)
        return (q.unsqueeze(1) @ w.double()).squeeze(1)*s*sc

    def mlp(x, u, d, us, ds):
        gate, up = matmul(x, u, us).chunk(2, dim=-1)
        y = F.silu(gate.clamp_max(10))*up.clamp(-10, 10)
        return matmul(y, d, ds)

    def split_up(w):
        gate, up = w.chunk(2, dim=-1)
        return torch.stack([torch.cat((a, b), dim=-1) for a, b in
                            zip(gate.chunk(2, dim=-1), up.chunk(2, dim=-1))])

    def as_bits(sc):
        return sc.float().contiguous().view(torch.int32).long()

    def as_real(sc):
        return sc.int().view(torch.float32).double()

    cases, empty, worst = 0, 0, 0.
    for e, k, t in ((8, 3, 5), (16, 6, 6), (32, 6, 6), (64, 6, 6),
                    (128, 3, 5), (192, 6, 6), (384, 6, 6)):
        half, h, i = e//2, 32, 32
        u = torch.randint(-8, 8, (e, h, 2*i), dtype=torch.int8)
        d = torch.randint(-8, 8, (e, i, h), dtype=torch.int8)
        su = (torch.rand(e, 2*i)*.05+.01).double()
        sd = (torch.rand(e, h)*.05+.01).double()
        bu = (8*u.float().sum(1)*su).float()
        bd = (8*d.float().sum(1)*sd).float()
        local_d = torch.stack(d.chunk(2, dim=1))
        sd_pair = as_bits(sd)[None, :, None, :].repeat(2, 1, 1, 1)
        bd_pair = 8*local_d.float().sum(2)*sd.float()
        meta = split_up(as_bits(su)), split_up(bu), sd_pair, bd_pair
        bad = sd_pair.clone()
        bad[1, -1, 0, -1] ^= 1
        u_pair, d_pair = pack(split_up(u)), pack(local_d)
        owned = []
        for rank in range(2):
            sl = slice(rank*half, (rank+1)*half)
            assert _merge_meta(*meta[:2], bad, bd_pair, rank) is None
            sc13, b13, sc2, b2 = _merge_meta(*meta, rank)
            assert torch.equal(as_real(sc13[:, 0]), su[sl])
            assert torch.equal(as_real(sc2[:, 0]), sd[sl])
            assert torch.equal(b13, bu[sl])
            torch.testing.assert_close(b2, bd[sl], atol=2e-5, rtol=1e-6)

            def merge(pair, gate_up):
                def gather(x, start, stop):
                    assert torch.equal(x, pair[rank, start:stop])
                    return pair[:, start:stop]
                # Odd chunk size exercises a range that crosses ownership.
                return unpack(_shard_bytes(pair[rank], rank, gather, gate_up, chunk=7))
            local_up, local_down = merge(u_pair, True), merge(d_pair, False)
            assert torch.equal(local_up, u[sl])
            assert torch.equal(local_down, d[sl])
            owned.append((local_up, local_down, as_real(sc13[:, 0]), as_real(sc2[:, 0])))

        x = torch.randn(t, h, dtype=torch.float64)
        scores = F.softplus(x @ torch.randn(h, e, dtype=torch.float64)).sqrt()
        bias = torch.rand(e, dtype=torch.float64)*.1
        rng = (scores+bias).topk(k, dim=-1).indices
        repeated = rng[0].repeat(t, 1)
        one_side = torch.arange(k).repeat(t, 1)
        shared = torch.randn(2, t, h, dtype=torch.float64)
        for ids in (rng, repeated, one_side, one_side+half):
            p = scores.gather(1, ids)
            p = 1.5*p/p.sum(dim=1, keepdim=True)
            ref = shared.sum(0)
            for j in range(k):
                chosen = ids[:, j]
                ref += p[:, j:j+1]*mlp(x, u[chosen], d[chosen], su[chosen], sd[chosen])
            partial = []
            active = 0
            for rank in range(2):
                invalid = _invalid(ids, rank, half)
                selected = (~invalid).flatten().nonzero().flatten()
                selected = selected[ids.flatten()[selected].argsort(stable=True)]
                idx = torch.full((t*k,), -777, dtype=torch.int32)
                idx[selected] = torch.arange(len(selected), dtype=torch.int32)
                idx = _local_row_idx(idx, invalid)
                assert bool((idx[invalid.flatten()] == -1).all())
                active += len(selected)
                dispatched = torch.full((t*k, h), float("nan"), dtype=torch.float64)
                if len(selected):
                    ex = ids.flatten()[selected]-rank*half
                    inputs = x[selected//k]
                    dispatched[:len(selected)] = mlp(inputs, *(w[ex] for w in owned[rank]))
                else:
                    empty += 1
                # An invalid row must be ignored even with NaNs in unused storage.
                valid = idx >= 0
                out = torch.zeros_like(dispatched)
                out[valid] = dispatched[idx[valid].long()]
                local = (out.view(t, k, h)*p[..., None]).sum(1)
                partial.append(local+shared[rank])
            actual = partial[0]+partial[1]
            assert active == t*k
            torch.testing.assert_close(actual, ref, rtol=1e-12, atol=1e-12)
            worst = max(worst, (actual-ref).abs().max().item())
            cases += 1
    assert empty >= 14
    _report(cpu_test="ok", cases=cases, sizes=_SIZES, empty_rank_cases=empty,
            max_abs=worst, check="int4_shards,scales,bias,global_topk,local_rows,sum")


if __name__ == "__main__":
    import sys
    if sys.argv[1:] != ["--cpu-test"]:
        raise SystemExit("Usage: TORCH_DEVICE_BACKEND_AUTOLOAD=0 python ep2.py --cpu-test")
    _cpu_test()
