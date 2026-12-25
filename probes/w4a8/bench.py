"""Local EP8 routed FFN only, after dispatch, before combine. Run from this directory."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import statistics

import torch
import torch_npu as n
from moe.fast_moe import _gmm, _w4, _clip_act, load_custom, transposed_int4_nz


def native(w1, w2, args, name, transposed=None):
    q, sx, ids, idx, groups = args
    if name == "cann":
        a = _gmm(q, sx, groups, w1)
        mid, sm = n.npu_dynamic_quant(n.npu_clipped_swiglu(
            a, interleaved=False, alpha=1., limit=10., bias=0.))
    elif name == "split":
        mid, sm = _clip_act(_gmm(q, sx, groups, w1))
    else:
        w, sc, b = w1
        kw = dict(x=q, weight=[w], weight_scale=[sc.squeeze(1)], x_scale=sx,
                  group_list=groups, weight_assist_matrix=[b], dequant_mode=0,
                  group_list_type=1)
        if name == "vllm":
            mid, sm = torch.ops._C_ascend.grouped_matmul_swiglu_quant_v2(**kw, swiglu_limit=10.)
        elif name in ("cann_v2", "cann_tuned"):
            mid, sm = n.npu_grouped_matmul_swiglu_quant_v2(**kw)
        else:
            raise ValueError(name)
    if name == "cann_tuned":
        return n.npu_grouped_matmul(
            [mid], [transposed], scale=[w2[1]], bias=[w2[2]], per_token_scale=[sm],
            split_item=2, group_type=0, group_list=groups, group_list_type=1,
            output_dtype=torch.bfloat16, tuning_config=[min(6, mid.size(0)), 1])[0]
    return _gmm(mid, sm, groups, w2)


def custom(w1, w2, args, up, down):
    q, sx, ids, idx, groups = args
    op = torch.ops.lx_a3_sparse
    mm = torch.ops.lx_a3_stream.gemm
    bits, tags = op.pack(q, ids, idx)
    raw = mm(bits, tags, w1[0], w1[1], up, 2)
    bits, sm = op.merge(raw, tags, w1[2], sx, True)
    raw = mm(bits, tags, w2[0], w2[1], down, 4)
    return op.merge(raw, tags, w2[2], sm, False)[0]


def test_case(cfg, stream, weights, e, m, hits, tuned):
    count, layers = cfg.samples + 5, cfg.layers
    rnd = random.Random(cfg.seed + e*100 + 10*m + hits)
    q, sx = n.npu_dynamic_quant(torch.randn(count*layers*m, 5120, dtype=torch.bfloat16, device='npu')*cfg.amp)
    ids = []
    for _ in range(count*layers):
        local = rnd.sample(range(e), hits)
        ids.append(sorted(local + [rnd.choice(local) for _ in range(m-hits)]))
    ids = torch.tensor(ids, dtype=torch.int32)
    groups = torch.zeros(count*layers, e, dtype=torch.long)
    groups.scatter_add_(1, ids.long(), torch.ones_like(ids, dtype=torch.long))
    assert groups.max().item() <= 6 and groups.sum().item() == count*layers*m
    feeds = (q.reshape(count,layers,m,5120), sx.reshape(count,layers,m),
             ids.reshape(count,layers,1,m).npu(), torch.arange(m,dtype=torch.int32).repeat(count,layers,1).npu(),
             groups.reshape(count,layers,e).npu())
    buf = [x[0].clone() for x in feeds]
    if cfg.cube_probe:
        # Timing control, not a valid FFN: replace the two matrix inputs by
        # INT4 bytes and remove pack, both vector tails and the data dependency.
        meta = ((ids << 8) | groups.gather(1, ids.long()).int()).reshape(count,layers,m).npu()
        bits2 = q[:, :2304].contiguous().reshape(count,layers,m,2304)
        static_meta, static_bits2 = meta[0].clone(), bits2[0].clone()
    def update(i):
        for b, data in zip(buf,feeds):
            b.copy_(data[i])
        if cfg.cube_probe:
            static_meta.copy_(meta[i])
            static_bits2.copy_(bits2[i])
    def run(name):
        outputs = []
        for j in range(layers):
            args = [v[j] for v in buf]
            w1, w2 = weights[j%len(weights)]
            if name == "cube_probe":
                mm = torch.ops.lx_a3_stream.gemm
                tags = static_meta[j]
                mm(args[0], tags, w1[0], w1[1], 256, 2)
                out = mm(static_bits2[j], tags, w2[0], w2[1], 512, 4)
            elif name[0].isdigit():
                a, b = map(int, name.split(","))
                out = custom(w1, w2, args, a, b)
            else:
                out = native(w1, w2, args, name, tuned[j%len(weights)])
            outputs.append(out)
        return outputs
    graphs, diffs = {}, {}
    cases = cfg.methods + (["cube_probe"] if cfg.cube_probe else [])
    for name in cases:
        update(0)
        run(name)
        update(0)
        run(name)
        update(0)
        stream.synchronize()
        g = torch.npu.NPUGraph()
        with torch.npu.graph(g, stream=stream):
            out = run(name)
        graphs[name] = (g, out)
        update(0)
        g.replay()
        stream.synchronize()
        print("input_mutated", name, [j for j, (v,f) in enumerate(zip(buf,feeds)) if not torch.equal(v.cpu(),f[0].cpu())],flush=True)
    times = defaultdict(list)
    for i in range(count):
        order = list(graphs)
        rnd.shuffle(order)
        ev = {}
        for name in order:
            # W4A8 vendor kernels can repack the input in place.
            update(i)
            start, end = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
            start.record()
            graphs[name][0].replay()
            end.record()
            ev[name] = (start, end)
        stream.synchronize()
        if i >= 5:
            for name,(start,end) in ev.items():
                times[name].append(round(start.elapsed_time(end)*1000/layers, 3))
        if i < 3 or i == count-1:
            ref = torch.stack(graphs[cfg.methods[0]][1]).cpu()
            assert torch.isfinite(ref.float()).all()
            for name, (_, out) in graphs.items():
                if name == "cube_probe":
                    continue
                got = torch.stack(out).cpu()
                assert torch.isfinite(got.float()).all()
                err = diffs.setdefault(name, [0,0.,0])
                err[0] += int((ref != got).sum())
                err[1] = max(err[1], (ref.float()-got.float()).abs().max().item())
                err[2] += ref.numel()
    diffs["cube_probe"]=[None,None,0]
    for name in cases:
        t = times[name]
        print(json.dumps(dict(e=e, rows=m, hits=hits, method=name, reference=cfg.methods[0],
                              layers=layers, banks=len(weights), seed=cfg.seed, amp=cfg.amp,
                              diff=diffs[name][0], max_abs=diffs[name][1], checked=diffs[name][2],
                              p50=statistics.median(t), p90=sorted(t)[int(.90*len(t))], us=t)),flush=True)


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--samples",type=int,default=31)
    p.add_argument("--layers",type=int,default=16)
    p.add_argument("--banks",type=int,default=4)
    p.add_argument("--seed",type=int,default=8791)
    p.add_argument("--cube-probe",action="store_true")
    p.add_argument("--amp",type=float,default=1.)
    p.add_argument("--cases",nargs="+",default=["48:4:4","48:5:5","48:8:8","48:10:9","16:1:1","16:2:1","16:4:3"])
    p.add_argument("--methods",nargs="+",default=["vllm","cann_v2","256,512"])
    cfg=p.parse_args()
    torch.npu.set_device(0)
    torch.npu.config.allow_internal_format=True
    torch.npu.manual_seed(cfg.seed)
    load_custom()
    for so in ("a3build/liblx_a3_candidate.so","a3streambuild/liblx_a3_stream.so"):
        torch.ops.load_library(str(Path("build",so).resolve()))
    stream=torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        gen=torch.Generator(device='npu:0').manual_seed(cfg.seed)
        banks={}
        tuned={}
        for spec in cfg.cases:
            e,m,hits=map(int,spec.split(":"))
            assert e in (48,16) and 1<=hits<=m<=36 and hits<=e
            if e not in banks:
                banks[e]=[(_w4(e,5120,4608,'npu:0',gen),_w4(e,2304,5120,'npu:0',gen))
                          for _ in range(cfg.banks)]
                tuned[e]=[transposed_int4_nz(w2[0]) if "cann_tuned" in cfg.methods else None
                          for _,w2 in banks[e]]
            test_case(cfg,stream,banks[e],e,m,hits,tuned[e])
    stream.synchronize()


if __name__ == "__main__":
    main()
