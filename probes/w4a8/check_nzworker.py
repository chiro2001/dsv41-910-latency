"""Exercise real vLLM 0.35 AllGatherCommImpl.fused_experts and T6/T5 worker hooks.

No process group, expert selection, shared MLP, or rank reduction. The MoE config
and worker context are constructed locally. Each layer has independent weights.
"""
import json
import os
from pathlib import Path
import random
import statistics as st
import sys
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np
import torch
import torch_npu as n
from runner import nz8910, w2pad910
from nzcheck import load_custom, scenario


def model(method, moe, i, seed, pack=None):
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    e = moe.num_local_experts
    t, top, _ = nz8910._shapes[e]
    up, down, *_ = scenario(t, e, top, seed+i, pack=pack)

    def w(t):
        return torch.nn.Parameter(n.npu_format_cast(t.view(torch.int8), 2).transpose(1, 2).contiguous(),
                                  requires_grad=False)

    def scale(t):
        return torch.nn.Parameter(t.int().view(torch.float32).view(e, -1, 1), requires_grad=False)

    def bias(t):
        return torch.nn.Parameter(t.unsqueeze(-1), requires_grad=False)

    layer = NS(moe_config=moe, router=NS(eplb_state=None), ascend_expert_map=None,
               ascend_mc2_mask=None, global_redundant_expert_num=0, apply_router_weight_on_input=False,
               activation=MoEActivation.SILU, ascend_pertoken_scale=None, w13_weight=w(up[0]),
               w2_weight=w(down[0]), w13_weight_scale=scale(up[1]), w2_weight_scale=scale(down[1]),
               w13_scale_bias=bias(up[2]), w2_scale_bias=bias(down[2]))
    method.process_weights_after_loading(layer)
    assert layer._lx_w2_pad and layer.w2_weight.shape == (e, 320, 640)
    return layer


@torch.inference_mode()
def measure(stream, method, moe, layers, count, seed):
    rng = random.Random(seed)
    gen = torch.Generator(device='npu').manual_seed(2*seed)
    e = moe.num_local_experts
    tokens, top, _ = nz8910._shapes[e]
    draft = e == 128
    repeat = 8 if draft else 1
    length = repeat*layers
    stride = ((tokens*top+7)//8)*8
    blocks = []
    for i in range(layers):
        blocks.append(model(method, moe, i, seed))
        if (i+1) % 5 == 0 or i+1 == layers:
            stream.synchronize()
            print('prepared', i+1, nz8910.coverage(e), flush=True)
    assert nz8910.coverage(e)['validated'] == layers
    orig = method.apply.__wrapped__
    labels = np.load(Path(__file__).with_name('routes.npz'))['draft128' if draft else 'target128'][:count+repeat-1, :layers]
    tags = torch.tensor(labels.astype(np.int32), device='npu').view(count+repeat-1, layers, tokens, top)
    assert tags.min() >= 0 and tags.max() < e
    x = torch.empty(length, tokens, 5120, device='npu', dtype=torch.bfloat16)
    ids = torch.empty(length, stride, device='npu', dtype=torch.int32)[:, :tokens*top].view(length, tokens, top)
    prob = torch.empty(length, stride, device='npu')[:, :tokens*top].view(length, tokens, top)

    def fresh(j):
        x.normal_(generator=gen)
        prob.uniform_(generator=gen)
        prob.div_(prob.sum(-1, keepdim=True))
        j %= count
        ids.copy_(tags[j:j+repeat].view(length, tokens, top))

    def call(i, fast, t=tokens, alternate=False):
        p, idx = prob[i, :t], ids[i, :t]
        if alternate:
            p = p.bfloat16()
            if fast and t == tokens:
                idx = idx.long()
        args = blocks[i % layers], x[i, :t], p, idx, None, None
        return method.apply(*args) if fast else orig(method, *args)

    def run(fast):
        return [call(i, fast).routed_out for i in range(length)]

    fresh(0)
    for t in (tokens-1, tokens):
        for alt in (False, True):
            a = call(0, False, t, alt)
            b = call(0, True, t, alt)
            assert torch.equal(a.routed_out.cpu(), b.routed_out.cpu())
            assert (b.expert_tokens is None) == (t == tokens)
            assert b.before_gmm2_evt is b.shared_activation_overlap_start_evt
            assert all(v is not None for v in (b.before_dispatch_evt, b.before_gmm2_evt, b.before_combine_evt))
    print(f'native and worker eager, T{tokens-1} fallback, events checked', flush=True)
    graphs = {}
    order = ['native', 'nz', 'nz-b', 'native-b']
    if seed % 2:
        order = ['nz', 'native', 'native-b', 'nz-b']
    for key in order:
        fast = key.startswith('nz')
        run(fast)
        stream.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            y = run(fast)
        graphs[key] = graph, y
    stats = nz8910.coverage(e)
    assert stats == dict(validated=layers, captured=layers, widths=[320], **{f't{tokens}':layers}), stats
    times = {key: [] for key in graphs}
    checked = 0
    for j in range(-5, count):
        fresh(j)
        rng.shuffle(order)
        events = {}
        for key in order:
            a, b = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
            a.record()
            graphs[key][0].replay()
            b.record()
            events[key] = a, b
        stream.synchronize()
        if j < 0:
            continue
        ref = torch.stack(graphs['native'][1]).cpu()
        assert torch.isfinite(ref).all()
        for key, (a, b) in events.items():
            times[key].append(round(a.elapsed_time(b)/repeat, 6))
            if key != 'native':
                y = torch.stack(graphs[key][1]).cpu()
                assert torch.equal(y, ref), (key, j, int((y != ref).sum()))
        checked += ref.numel()
        if j % 32 == 0 or j == count-1:
            print('checked', j, checked, flush=True)
    for key, v in times.items():
        print(json.dumps(dict(path=key, layers=layers, steps=count, seed=seed, checked=checked,
                              coverage=stats, mean_ms=st.mean(v), p95_ms=sorted(v)[int(.95*count)], ms=v)),
              flush=True)


def main(layers, count, seed, experts=384, test=measure):
    from vllm.forward_context import override_forward_context
    import vllm_ascend.ascend_config as cfg
    from vllm_ascend.ops.fused_moe.moe_comm_method import AllGatherCommImpl
    import vllm_ascend.quantization.methods.w4a8.w4a8 as w4

    assert experts in (384, 128) and 1<=layers<=(3 if experts==128 else 40)
    moe = NS(swiglu_limit=10., is_sequence_parallel=False, tp_size=8, ep_size=1, pcp_size=1,
             dp_size=1, num_experts=experts, num_local_experts=experts, experts_per_token=6 if experts==384 else 3,
             activation_situ_beta=None, activation_situ_linear_beta=None)
    config = NS(ascend_compilation_config=None, eplb_config=None, multistream_overlap_shared_expert=True,
                ascend_fusion_config=NS(fusion_ops_gmmswigluquant=True))
    cls = w4.AscendW4A8DynamicFusedMoEMethod
    method = cls.__new__(cls)
    method.tp_size = 8
    method.is_per_channel_weight = True
    method.use_expert_weight_list = False
    method.quant_method = w4.ASCEND_QUANTIZATION_METHOD
    comm = AllGatherCommImpl.__new__(AllGatherCommImpl)
    comm.moe_config = moe
    comm.lora_context = None
    comm.token_dispatcher = comm._get_token_dispatcher()
    ctx = NS(additional_kwargs=dict(moe_comm_method=comm))
    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with override_forward_context(ctx), patch.object(cfg, '_ASCEND_CONFIG', config), \
         patch.object(w4, 'draft_megamoe_requires_mxfp', return_value=True), torch.npu.stream(stream):
        w2pad910.install()
        nz8910.install(draft=experts==128 or os.getenv('LX_REUSE')=='1')
        test(stream, method, moe, layers, count, seed)


if __name__ == '__main__':
    assert __debug__ and os.getenv('TASK_QUEUE_ENABLE') == '1'
    torch.npu.set_device(0)
    torch.npu.config.allow_internal_format = True
    load_custom()
    main(*map(int, sys.argv[1:]))
