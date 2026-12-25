"""Standalone A3 GMM and complete MoE accuracy, replay, and cold measurements."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from moe import a3_adapter, a3_sparse


def pack_pair(x):
    return (x[..., ::2] & 15) | (x[..., 1::2] << 4)


def cpu_pack(q, ids, idx):
    high = q >> 4
    low = (q & 15)-8
    packed = torch.cat((pack_pair(high), pack_pair(low)), dim=-1)
    sorted_ids = torch.empty_like(idx)
    sorted_ids[idx.long()] = ids.flatten()
    counts = torch.bincount(sorted_ids.long())
    return packed, (sorted_ids << 8) | counts[sorted_ids.long()].int()


def unpack(x):
    return torch.stack(((x << 4) >> 4, x >> 4), dim=-1).flatten(-2)


def cpu_test():
    tests = 0
    for t, k, e in [(6, 6, 16), (5, 3, 8), (6, 6, 384), (5, 3, 128)]:
        for width in (128, 256, 384, 512, 576, 640, 768, 1024):
            for inner, n in ((5120, 2304), (5120, 4608), (1152, 5120), (2304, 5120)):
                for hits in (e, k):
                    m = t*k
                    ids = torch.randn(t, hits).topk(k).indices.int()
                    idx = ids.flatten().argsort(stable=True).argsort().int()
                    q = torch.randint(-128, 128, (m, inner), dtype=torch.int8)
                    bits, info = cpu_pack(q, ids, idx)
                    hi, lo = (unpack(z).int() for z in bits.chunk(2, dim=-1))
                    assert torch.equal(16*hi+lo+8, q.int())
                    # Every row/column tile must be covered by exactly one of the
                    # 24 cubes, including the final half tile at 2304 channels.
                    tiles = (n+width-1)//width
                    visited = torch.zeros((m, tiles), dtype=torch.int32)
                    for core in range(24):
                        start = 0
                        work = core
                        while start < m:
                            eid, size = divmod(int(info[start]), 256)
                            assert 0 < size <= t and start+size <= m
                            assert bool(((info[start:start+size] >> 8) == eid).all())
                            while work < tiles:
                                visited[start:start+size, work] += 1
                                work += 24
                            work -= tiles
                            start += size
                    assert bool((visited == 1).all())
                    tests += 1
    emit(cpu_gemm="ok", tests=tests)


def emit(**record):
    print(json.dumps(record), flush=True)


def compare(got, ref):
    a, b = (z.detach().cpu().double().flatten() for z in (got, ref))
    return dict(diff=int((a != b).sum()), finite=bool(a.isfinite().all()),
                max_abs=(a-b).abs().max().item(),
                rel_l2=((a-b).norm()/b.norm().clamp_min(1e-25)).item())


def group_checks(args, m, x, info):
    import torch_npu as n
    from moe.fast_moe import _gmm
    from a3_test import native_dispatch
    from bench import timing
    op = torch.ops.lx_a3_sparse
    p, ids = m.route(x)
    q, idx, grp, scale = native_dispatch(n, x, ids, m.e, 0, m.e)
    actual = {**info, "active": int((grp.cpu() > 0).sum()), "counts": [int(g) for g in grp.cpu() if g > 0]}
    qpack, tags = op.pack(q, ids, idx)
    expected = cpu_pack(q.cpu(), ids.cpu(), idx.cpu())
    assert torch.equal(qpack.cpu(), expected[0])
    assert torch.equal(tags.cpu(), expected[1])
    if args.direct:
        bits, cidx, metadata, cs = torch.ops.lx_a3_moe.dispatch(x, ids, 0, m.e, True)
        custom_expected = cpu_pack(q.cpu(), ids.cpu(), cidx.cpu())
        direct_diff = compare(bits, custom_expected[0])
        emit(**actual, direct=True, pack_compare=direct_diff, index_diff=compare(idx, cidx),
             tags_compare=compare(metadata, custom_expected[1]), scale_compare=compare(cs, scale))
        assert not direct_diff["diff"] and torch.equal(metadata.cpu(), custom_expected[1])
    emit(**actual, pack=True)
    if args.only_pack:
        return
    a, ts = m.up(q.clone(), scale, grp)
    apack, aux = op.pack(a, ids, idx)
    ae = cpu_pack(a.cpu(), ids.cpu(), idx.cpu())
    assert torch.equal(apack.cpu(), ae[0]) and torch.equal(aux.cpu(), ae[1])
    down = _gmm(a.clone(), ts, grp, m.w2)
    for name, bits, weight, scale_in, reference in (
            ("up", qpack, m.w13, scale, a), ("down", apack, m.w2, ts, down)):
        w, sc, bias = weight
        assert n.get_npu_format(w) == 29
        if args.bench:
            fn = (lambda: m.up(q.clone(), scale, grp)) if name == "up" else (lambda: _gmm(a.clone(), ts, grp, weight))
            emit(**actual, op=f"native_{name}", **timing(fn, warm=3, n_sample=9, reps=3, unroll=4))
        for tile in args.tiles:
            raw = op.gemm(bits, tags, w, sc, tile)
            # Force the cube launch to complete before testing the vector epilogue.
            torch.npu.synchronize()
            got, got_scale = op.merge(raw, tags, bias, scale_in.view(-1), False)
            cmp = compare(got, reference)
            scale_err = compare(got_scale, ts) if name == "up" else None
            emit(**actual, op=name, tile=tile, compare=cmp, scale=scale_err)
            if args.strict and (cmp["diff"] or (scale_err and scale_err["diff"])):
                raise RuntimeError(f"non-identical {name} with tile {tile}")
            if args.bench:
                for op_name, fn in (
                    ("cube", lambda: op.gemm(bits, tags, w, sc, tile)),
                    ("vector", lambda: op.merge(raw, tags, bias, scale_in.view(-1), False)),
                    ("full", lambda: a3_sparse.project(bits, tags, scale_in, weight, tile)),
                ):
                    emit(**actual, op=f"{op_name}_{name}", tile=tile,
                         **timing(fn, warm=3, n_sample=9, reps=3, unroll=4))


def complete_checks(args, models, x, info):
    from bench import timing
    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    for stage in args.stages:
        for sparse in args.sparse:
            cases = (args.pairs or args.tiles) if sparse != "0" else [None]
            trials = [(tile, s) for tile in cases for s in (args.schedules if sparse != "0" else [0])]
            for tile, schedule in trials:
                config = a3_sparse.bind(sparse, str(tile))
                if args.memory:
                    def project(packed, tags, xscale, weights, width, *, split=False):
                        w, sc, bias = weights
                        policy = (schedule >> 3) if w.shape[1] == 1152 else (schedule & 7)
                        raw = torch.ops.lx_a3_sparse.gemm(packed, tags, w, sc, width, policy)
                        return torch.ops.lx_a3_sparse.merge(raw, tags, bias, xscale.view(-1), split)
                    a3_sparse.project = project
                meta = dict(**info, stage=stage, sparse=sparse, tile=tile, direct=args.direct,
                            schedule=schedule)
                # Native reference includes the separate unpermute and BF16 add.
                exact = models[0]
                exact.sparse = None
                ref = a3_adapter.run(exact, x, "native")
                for m in models:
                    m.sparse = config
                    m.direct = args.direct
                got = a3_adapter.run(exact, x, stage)
                cmp = compare(got, ref)
                if args.strict and cmp["diff"]:
                    emit(**meta, compare=cmp)
                    raise RuntimeError("MoE eager mismatch")
                with torch.npu.stream(stream):
                    static = x.clone()
                    for _ in range(3):
                        a3_adapter.run(exact, static, stage)
                    g = torch.npu.NPUGraph()
                    with torch.npu.graph(g, stream=stream):
                        out = a3_adapter.run(exact, static, stage)
                    replay = []
                    for j in range(args.replays):
                        static.copy_(torch.randn_like(x)*(1+j%4))
                        g.replay()
                        exact.sparse = None
                        want = a3_adapter.run(exact, static, "native")
                        exact.sparse = config
                        replay.append(compare(out, want))
                    stream.synchronize()
                torch.npu.current_stream().wait_stream(stream)
                if args.strict and any(z["diff"] for z in replay):
                    emit(**meta, compare=cmp, replay=replay)
                    raise RuntimeError("MoE graph mismatch")
                def run_layers():
                    for m in models:
                        y = a3_adapter.run(m, x, stage)
                    return y
                record = {}
                if args.bench:
                    data = timing(run_layers, warm=3, n_sample=args.samples, reps=3, unroll=args.unroll)
                    record.update(median_us=data["median_us"]/len(models),
                                  all_us=[round(z/len(models), 3) for z in data["all_us"]])
                emit(**meta, compare=cmp, replay=replay, **record)


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", type=int)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--shapes", nargs="+", default=["6:16:1152", "5:8:1152"])
    ap.add_argument("--tiles", type=int, nargs="+", default=[256])
    ap.add_argument("--direct", action="store_true")
    ap.add_argument("--memory", action="store_true")
    ap.add_argument("--schedules", type=int, nargs="+", default=[0])
    ap.add_argument("--pairs", nargs="+")
    ap.add_argument("--unroll", type=int, default=2)
    ap.add_argument("--replays", type=int, default=4)
    ap.add_argument("--samples", type=int, default=11)
    ap.add_argument("--seed", type=int, default=7065)
    ap.add_argument("--draft-hits", type=int, default=0)
    ap.add_argument("--groups", action="store_true")
    ap.add_argument("--only-pack", action="store_true")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--layers", type=int, default=1)
    ap.add_argument("--stages", nargs="+", default=["native", "both"])
    ap.add_argument("--sparse", nargs="+", default=["0"])
    ap.add_argument("--hits", type=int, default=0)
    args = ap.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    if args.cpu:
        return cpu_test()
    if args.device is None:
        ap.error("--device is required")
    import torch_npu
    from moe.fast_moe import FastMoE
    torch.npu.set_device(args.device)
    device = f"npu:{args.device}"
    if args.direct or any(z != "native" for z in args.stages):
        a3_adapter.load_kernels()
    if args.memory:
        torch.ops.load_library(str(Path(__file__).resolve().parent/"a3build"/"liblx_a3_memory.so"))
    if args.groups or args.only_pack or any(z != "0" for z in args.sparse):
        a3_sparse.load_sparse()
    for shape in args.shapes:
        t, e, i = map(int, shape.split(":"))
        k = 6 if t == 6 else 3
        x = torch.randn(t, 5120, dtype=torch.bfloat16, device=device)
        # Leave ample room for common workspace, caches and graph capture.
        estimate = e*5120*i*1.5*args.layers
        if estimate > 34*2**30:
            raise ValueError("Requested cold layers exceed the benchmark budget")
        models = [FastMoE(e, k, intermediate=i, device=device, seed=137+j, fused=True,
                          fused_shared=True, overlap=True) for j in range(args.layers)]
        limit = args.draft_hits if t == 5 and args.draft_hits else args.hits
        if limit:
            assert k <= limit <= e
            for model in models:
                model.bias[limit:] = -1e3
            del model
        hits = [m.route(x)[1].cpu().unique().numel() for m in models]
        meta = dict(t=t, e=e, i=i, layers=args.layers, hits=hits, unroll=args.unroll, seed=args.seed)
        if args.groups or args.only_pack:
            group_checks(args, models[0], x, meta)
        else:
            complete_checks(args, models, x, meta)
        del models, x
        torch.npu.synchronize()
        torch.npu.empty_cache()


if __name__ == "__main__":
    main()
