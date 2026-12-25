"""A3 cold, changing-route TP2 per-rank GMM and full MoE graph tests.

All timing samples replay one captured graph. Input and expert changes occur
between samples, outside the timed regions. In 'rolling' mode layers alternate
two distinct expert banks and have independent shared weights and gate logits.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import statistics
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from moe import a3_adapter, a3_sparse, a3_stream

TILES = {5120: (2304, (64, 128, 192, 256, 384, 768)),
         1152: (5120, (256, 512, 640, 1024))}


def emit(**info):
    print(json.dumps(info, separators=(",", ":")), flush=True)


def cpu_check():
    import re
    source = Path(__file__).with_name("a3_stream.asc").read_text()
    matches = re.findall(r"STREAM_LAUNCH\(([0-9,]+)\)", source)
    all_shapes = set()
    ncheck = 0
    for match in matches:
        k, n, w, sl, vk = map(int, match.split(","))
        all_shapes.add((k, n, w))
        assert w*sl//2 <= 192*1024 and w*vk//2 <= 32768
        assert k%sl == sl%vk == n%w == vk%64 == w%64 == 0
        assert 16*w*4 <= 65536
        # Each B read starts at (n_plane, k_offset) in units of 32 bytes.
        # Subsequent loads transpose a 64x64 INT4 block into 4 L0B fragments.
        coverage = torch.zeros(w//64, k//64, dtype=torch.int32)
        for off in range(0, k, sl):
            for i in range(0, sl, vk):
                for j in range(0, vk, 64):
                    coverage[:, (off+i+j)//64] += 1
                    assert (i+j)*64 + (w//64-1)*sl*64 + 4096 <= w*sl
                    assert (j+64)*w <= w*vk
        assert coverage.min() == coverage.max() == 1
        for m in [15, 36]:
            for live in range(3 if m == 15 else 6, m+1):
                sizes = [m//live + (i < m%live) for i in range(live)]
                covered = torch.zeros(m, n//w, dtype=torch.int32)
                for core in range(24):
                    cursor = core
                    start = 0
                    for hits in sizes:
                        while cursor < n//w:
                            covered[start:start+hits, cursor] += 1
                            cursor += 24
                        cursor -= n//w
                        start += hits
                assert covered.min() == covered.max() == 1
                ncheck += 1
    assert all_shapes == {(k, n, w) for k, (n, ws) in TILES.items() for w in ws}
    emit(cpu_ok=True, cases=ncheck)


def setup(a, dev):
    from moe.fast_moe import FastMoE, _w8
    class V41(FastMoE):
        def route(self, x):
            logits = torch.mm(x, self.gate, out_dtype=torch.float32)
            p, ids, _ = torch.ops._C_ascend.moe_gating_top_k_hash(
                x=logits, k=self.k, bias=self.bias, group_select_mode=1, renorm=0,
                norm_type=2, out_flag=False, routed_scaling_factor=1.5)
            return p.float(), ids.int()
    if a.banks*a.e*5120*1152*1.5 + a.layers*20e6 > 32*2**30:
        raise ValueError("Requested weights exceed allocation budget")
    k = 6 if a.tokens == 6 else 3
    banks = [V41(a.e, k, intermediate=1152, device=dev, seed=a.seed+j,
                     fused=True, fused_shared=True, overlap=True) for j in range(a.banks)]
    layers = []
    for j in range(a.layers):
        m = copy.copy(banks[j%a.banks])
        g = torch.Generator(device="cpu").manual_seed(a.seed+j+123456)
        m.gate = (torch.randn(5120,a.e,generator=g)/5120**.5).bfloat16().T.contiguous().to(dev).T
        bias = torch.randn(a.e,generator=g)*.03
        if a.restrict:
            bias[torch.randperm(a.e, generator=g)[a.restrict:]] = -1e3
        m.bias = bias.to(dev)
        if j >= a.banks:
            gen = torch.Generator(device=dev).manual_seed(a.seed+123456+j)
            m.s13 = _w8(5120, 2304, dev, gen)
            m.s2 = _w8(1152, 5120, dev, gen)
            m.s13_fp = m.s13[1].float()
        m.default_stream = m.stream
        m.sparse = None
        m.direct = False
        layers.append(m)
    return layers


def inputs(a, models, dev, mode):
    import torch_npu as n
    total = a.samples+a.warm
    shape = (total, a.layers, a.tokens, 5120)
    gen = torch.Generator(device=dev).manual_seed(a.seed+51642)
    x = torch.randn(shape, device=dev, dtype=torch.bfloat16, generator=gen)
    if mode == "fixed":
        x = x[0:1,:1].expand(*shape).contiguous()
    flat = [(m, x[s,j]) for s in range(total) for j,m in enumerate(models)]
    ids = torch.stack([m.route(v)[1] for m,v in flat])
    active = [set(map(int,row)) for row in ids.cpu().flatten(1).tolist()]
    lookback = 1 if mode == "fixed" else a.banks
    overlap = [len(s & p) for s,p in zip(active[lookback:],active)]
    counts = [len(s) for s in active]
    workloads = [sum(counts[i:i+a.layers])/a.layers for i in range(a.warm*a.layers,len(counts),a.layers)]
    meta = dict(tokens=a.tokens, e=a.e, pattern=mode, layers=a.layers,
                banks=lookback, seed=a.seed, restrict=a.restrict,
                hits=round(statistics.mean(workloads),3), min_hits=min(counts), max_hits=max(counts),
                hits_by_step=[round(v,3) for v in workloads],
                same_bank_overlap=round(statistics.mean(overlap),3))
    data = {"full": [x]}
    if set(a.modes) & {"up","down"}:
        tags, bit1, bit2 = [], [], []
        for (m,v), route in zip(flat, ids):
            q, idx, grp, scale = n.npu_moe_init_routing_v2(
                v, route, active_num=route.numel(), expert_num=m.e,
                expert_tokens_num_type=1, expert_tokens_num_flag=True,
                active_expert_range=[0, m.e], quant_mode=1)
            up, info = torch.ops.lx_a3_sparse.pack(q, route, idx)
            tags.append(info)
            bit1.append(up)
            if "down" in a.modes:
                y,_ = m.up(q, scale, grp)
                bit2.append(torch.ops.lx_a3_sparse.pack(y, route, idx)[0])
        def batch(z):
            return torch.stack(z).unflatten(0,(total,a.layers))
        aux = batch(tags)
        data["up"] = [batch(bit1),aux]
        if bit2:
            data["down"] = [batch(bit2),aux]
    return data, meta


def operation(models, mode, spec):
    if mode == "full":
        ordered = spec.endswith(".pace")
        spec = spec.removesuffix(".pace")
        serial = spec.endswith(".serial")
        spec = spec.removesuffix(".serial")
        if spec == "native":
            config = None
        else:
            a3_sparse.project = a3_stream.bind("-384,-1024" if spec == "candidate" else spec)
            config = ("both",384,1024)
        for m in models:
            m.sparse = config
            m.stream = None if serial else m.default_stream
        def run(x):
            if ordered:
                selected = "-384,-1024" if spec == "candidate" else spec
                return [a3_stream.pace(m, v, selected) for m,v in zip(models,x)]
            return [a3_adapter.run(m, v, "native") for m,v in zip(models,x)]
    else:
        if spec == "candidate":
            spec = "-384" if mode == "up" else "-1024"
        weights = [m.w13 if mode == "up" else m.w2 for m in models]
        def run(x, tags):
            return [a3_stream._launch(spec, v, tag, weight) for v,tag,weight in zip(x,tags,weights)]
    return run


def check(outputs, expected):
    out = torch.stack(outputs).cpu()
    if not torch.equal(out,expected):
        mismatch = int((out!=expected).sum())
        err = float((out.float()-expected.float()).abs().max())
        raise AssertionError(f"Mismatch {mismatch}/{out.numel()}, max={err}, got={out.flatten()[:12]} expected={expected.flatten()[:12]}")
    return out.numel()


def measure(a, stream, models, data, mode, spec, meta, refs):
    fn = operation(models, mode, spec)
    checked = 0
    for i in range(min(a.check,len(refs))):
        checked += check(fn(*(v[i] for v in data)), refs[i])
    static = [v[0].clone() for v in data]
    for _ in range(2):
        fn(*static)
    stream.synchronize()
    g = torch.npu.NPUGraph()
    with torch.npu.graph(g, stream=stream):
        out = fn(*static)
    def replay_input(i):
        for v,src in zip(static,data):
            v.copy_(src[i])
    for i in range(min(a.check,len(refs))):
        replay_input(i)
        g.replay()
        checked += check(out, refs[i])
    for i in range(a.warm):
        replay_input(i)
        g.replay()
    stream.synchronize()
    timers = [(torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)) for _ in range(a.samples)]
    for i,(start,stop) in enumerate(timers, a.warm):
        replay_input(i)
        start.record()
        g.replay()
        stop.record()
    stream.synchronize()
    times = [round(start.elapsed_time(stop)*1e3/a.layers,3) for start,stop in timers]
    median = statistics.median(times)
    size = {"full":1.5, "up":1., "down":.5}[mode]*5120*1152*meta["hits"]
    emit(**meta, mode=mode, spec=spec, checked=checked, diff=0, median_us=median,
         weight_GBs=round(size/median/1000,2), p90_us=sorted(times)[int(.9*a.samples)], times_us=times)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tokens",type=int,default=6,choices=(5,6))
    p.add_argument("--experts",dest="e",type=int,default=384)
    p.add_argument("--restrict",type=int,default=0)
    p.add_argument("--layers",type=int,default=16)
    p.add_argument("--banks",type=int,default=2)
    p.add_argument("--samples",type=int,default=13)
    p.add_argument("--warm",type=int,default=3)
    p.add_argument("--check",type=int,default=2)
    p.add_argument("--seed",type=int,default=123)
    p.add_argument("--patterns",nargs="+",default=["rolling"],choices=["rolling","fixed"])
    p.add_argument("--modes",nargs="+",default=["up","down","full"],choices=["up","down","full"])
    p.add_argument("--up",nargs="+",default=["candidate","384","64","128","192","256","768"])
    p.add_argument("--down",nargs="+",default=["candidate","1024","256","512","640"])
    p.add_argument("--full",nargs="+",default=["native","candidate","384,1024"])
    p.add_argument("--cpu",action="store_true")
    p.add_argument("--device",type=int)
    a = p.parse_args()
    if a.cpu:
        cpu_check()
        return
    if a.device is None:
        p.error("Explicit --device required")
    assert 0<a.layers<=48 and 0<a.banks<=a.layers and a.layers%a.banks==0
    assert 0<a.check<=a.samples and 0<a.warm<=8 and 0<a.samples<=64
    assert 6<=a.e<=384 and (a.restrict==0 or 6<=a.restrict<=a.e)
    import torch_npu
    torch.npu.set_device(a.device)
    dev = f"npu:{a.device}"
    os.environ["LX_A3_CANDIDATE"] = "1"
    a3_sparse.load_sparse()
    a3_stream.load()
    layers = setup(a, dev)
    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        for pattern in a.patterns:
            models = layers if pattern == "rolling" else [layers[0]]*a.layers
            feeds, meta = inputs(a, models, dev, pattern)
            for mode in a.modes:
                data = feeds[mode]
                baseline = operation(models, mode, "native" if mode=="full" else "candidate")
                refs = [torch.stack(baseline(*(src[i] for src in data))).cpu() for i in range(a.check)]
                for spec in getattr(a,mode):
                    measure(a, stream, models, data, mode, spec, meta, refs)
    torch.npu.current_stream().wait_stream(stream)
    torch.npu.synchronize()


if __name__ == "__main__":
    main()
