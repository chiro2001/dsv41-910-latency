"""One rank of the ModelSlim W4A8 AllGather expert path, after Top-K."""
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch
import os
import sys
import json
import random
import statistics as st

import numpy as np
import torch
import torch_npu as n

from moe.fast_moe import _w4, load_custom


def model(method, moe, rank, seed, pack=None):
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    e = moe.num_local_experts
    gen = torch.Generator(device='npu').manual_seed(seed)
    up = _w4(e, 5120, 4608, 'npu', gen, pack=pack)
    down = _w4(e, 2304, 5120, 'npu', gen, pack=pack)
    def w(t):
        return torch.nn.Parameter(n.npu_format_cast(t.view(torch.int8), 2).transpose(1, 2).contiguous(),
                                  requires_grad=False)

    def scale(t):
        return torch.nn.Parameter(t.int().view(torch.float32).view(e, -1, 1), requires_grad=False)

    def bias(t):
        return torch.nn.Parameter(t.unsqueeze(-1), requires_grad=False)

    mapping = torch.full((moe.num_experts,), -1, dtype=torch.int32, device='npu')
    mapping[rank*e:(rank+1)*e] = torch.arange(e, dtype=torch.int32, device='npu')
    layer = NS(moe_config=moe, router=NS(eplb_state=None), ascend_expert_map=mapping,
               ascend_mc2_mask=None, global_redundant_expert_num=0, apply_router_weight_on_input=False,
               activation=MoEActivation.SILU, ascend_pertoken_scale=None, w13_weight=w(up[0]),
               w2_weight=w(down[0]), w13_weight_scale=scale(up[1]), w2_weight_scale=scale(down[1]),
               w13_scale_bias=bias(up[2]), w2_scale_bias=bias(down[2]))
    method.process_weights_after_loading(layer)
    assert layer.w13_weight.shape == (e, 5120, 576) and layer.w2_weight.shape == (e, 2304, 640)
    return layer


def fused(layer, x, p, ids, rank, cfg=(256,512,2,4,8)):
    ops = torch.ops.lxr_ep8
    mid, sm, idx, tags = ops.up(x, ids, layer.w13_weight, layer.w13_weight_scale, layer.w13_scale_bias,
                               rank * layer.moe_config.num_local_experts, cfg[0], cfg[2])
    raw = ops.down(mid, tags, layer.w2_weight, layer.w2_weight_scale, cfg[1], cfg[3])
    return ops.combine(raw, layer.w2_scale_bias, sm, idx, tags, p, cfg[4])


@torch.inference_mode()
def measure(stream, method, moe, layers, count, seed, rank):
    rng = random.Random(seed)
    gen = torch.Generator(device='npu').manual_seed(2*seed)
    e = moe.num_local_experts
    t, k = (6,6) if e == 48 else (5,3)
    stride = ((t*k+7)//8)*8
    blocks = []
    for i in range(layers):
        blocks.append(model(method, moe, rank, seed+i))
        if (i+1) % 5 == 0 or i+1 == layers:
            stream.synchronize()
            print('prepared', i+1, flush=True)
    labels = np.load(Path(__file__).with_name('routes.npz'))['target128' if e==48 else 'draft128'][:count,:layers]
    original = labels.astype(np.int32).reshape(count,layers,t,k)
    busy = os.getenv('EP_BUSY') == '1'
    if busy:
        from ep_rank import busiest
        chosen, _, _ = busiest(labels, e*8, 8, dest=rank)
        original = chosen.reshape(count, layers, t, k)
    tags = torch.tensor(original, device='npu')
    x = torch.empty(layers, t, 5120, device='npu', dtype=torch.bfloat16)
    ids = torch.empty(layers, stride, device='npu', dtype=torch.int32)[:, :t*k].view(layers,t,k)
    prob = torch.empty(layers, stride, device='npu')[:, :t*k].view(layers,t,k)
    orig = method.apply.__wrapped__
    def fresh(j):
        x.normal_(generator=gen)
        prob.uniform_(generator=gen)
        prob.div_(prob.sum(-1, keepdim=True))
        ids.copy_(tags[j%count])
    def call(i, fast):
        args = blocks[i], x[i], prob[i], ids[i], None, None
        if fast:
            return method.apply(*args).routed_out
        return orig(method,*args).routed_out
    fresh(0)
    for m in (t*k, 0, 1, t*k//2, 3):
        a = np.arange(t*k, dtype=np.int32) % min(e,7) + rank*e
        a[rng.sample(range(t*k), t*k-m)] = ((rank+1)%8)*e
        ids[0].copy_(torch.tensor(a.reshape(t,k), device='npu'))
        ref, y = call(0, False).cpu(), call(0, True).cpu()
        diff = (ref!=y)
        print('check',m,int(diff.sum()),float((ref.float()-y.float()).abs().max()),flush=True)
        assert torch.isfinite(ref).all() and torch.equal(y,ref)
    for length in (t-1,t):
        args = blocks[0], x[0,:length], prob[0,:length].bfloat16(), ids[0,:length], None, None
        a = orig(method,*args)
        b = method.apply(*args[:3], args[3].long() if length==t else args[3], None, None)
        assert torch.equal(a.routed_out.cpu(), b.routed_out.cpu())
        assert (b.expert_tokens is None) == (length == t)
        assert b.before_gmm2_evt is b.shared_activation_overlap_start_evt
        assert all(v is not None for v in (b.before_dispatch_evt,b.before_gmm2_evt,b.before_combine_evt))
    print(f'native and worker eager, T{t-1} fallback, events checked', flush=True)
    graphs = {}
    order = ['native','ep','ep-b','native-b'] if seed%2==0 else ['ep','native','native-b','ep-b']
    fresh(0)
    for key in order:
        fast = key.startswith('ep')
        for i in range(layers):
            call(i,fast)
        stream.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            output = [call(i,fast) for i in range(layers)]
        graphs[key] = graph, output
    from runner import ep8910
    coverage = ep8910.coverage()['target' if t==6 else 'draft']
    assert coverage == dict(validated=layers, seen=layers, captured=layers, owners=[rank]),coverage
    times = {key: [] for key in graphs}
    checked = 0
    for j in range(-5,count):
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
        for key, (a,b) in events.items():
            times[key].append(round(a.elapsed_time(b), 6))
            if key != 'native':
                y = torch.stack(graphs[key][1]).cpu()
                assert torch.equal(y, ref), (key,j,int((y!=ref).sum()))
        checked += ref.numel()
        if j % 32 == 0 or j == count-1:
            print('checked', j, checked, flush=True)
    for key,v in times.items():
        print(json.dumps(dict(path=key, layers=layers, steps=count, rank=rank, seed=seed, busy=busy, coverage=coverage, checked=checked,
                              mean_ms=st.mean(v), p95_ms=sorted(v)[int(.95*count)], ms=v)), flush=True)


def main(layers, count, seed, rank=0, experts=384, test=measure):
    from vllm.forward_context import override_forward_context
    import vllm_ascend.ascend_config as cfg
    from vllm_ascend.ops.fused_moe.moe_comm_method import AllGatherCommImpl
    import vllm_ascend.ops.fused_moe.token_dispatcher as td
    import vllm_ascend.quantization.methods.w4a8.w4a8 as w4
    assert experts in (384,128) and 0 <= rank < 8 and 1<=layers<=40
    moe = NS(swiglu_limit=10., is_sequence_parallel=False, tp_size=1, ep_size=8, ep_rank=rank, pcp_size=1,
             dp_size=1, num_experts=experts, num_local_experts=experts//8, experts_per_token=6 if experts==384 else 3,
             activation_situ_beta=None, activation_situ_linear_beta=None)
    config = NS(ascend_compilation_config=None, eplb_config=None, multistream_overlap_shared_expert=True,
                ascend_fusion_config=NS(fusion_ops_gmmswigluquant=True))
    cls = w4.AscendW4A8DynamicFusedMoEMethod
    method = cls.__new__(cls)
    method.tp_size = 1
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
         patch.object(w4, 'draft_megamoe_requires_mxfp', return_value=True), \
         patch.object(td,'get_ep_group',return_value=NS(rank_in_group=rank)), torch.npu.stream(stream):
        if test == measure:
            from runner import ep8910
            ep8910.install()
        test(stream, method, moe, layers, count, seed, rank)


if __name__=='__main__':
    assert __debug__ and os.getenv('TASK_QUEUE_ENABLE') == '1'
    torch.npu.set_device(0)
    torch.npu.config.allow_internal_format = True
    load_custom()
    main(*map(int,sys.argv[1:]))
