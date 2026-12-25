"""Numerical and NPU graph regression tests for A3 dispatch/combine."""
import argparse
import json
from pathlib import Path

import torch


def report(**data):
    print(json.dumps(data), flush=True)


def samples(t, e, trials):
    k = 6 if t == 6 else 3
    for i in range(trials):
        x = torch.randn(t, 5120, dtype=torch.bfloat16)
        scores = torch.nn.functional.softplus(torch.randn(t, e)).sqrt()
        ids = (scores+torch.randn(1, e)*.1).topk(k).indices
        if i%6 == 1:
            ids = torch.arange(k).expand(t, k)
        elif i%6 == 2:
            ids = torch.arange(e-k, e).expand(t, k)
            x.zero_()
        elif i%6 == 3:
            ids = ids[0][None, :].expand(t, k)
            x.mul_(100)
        elif i%6 == 4:
            x = (torch.arange(5120)%255-127).bfloat16().repeat(t, 1)
        elif i%6 == 5:
            x.mul_(.0001)
        p = scores.gather(1, ids)
        p = 1.5*p/p.sum(1, keepdim=True)
        if i%3 == 1:
            p[0, 0] = 0.
        yield (x.contiguous(), ids.int().contiguous(), p.float(),
               torch.randn(t*k, 5120, dtype=torch.bfloat16),
               torch.randn(t, 5120, dtype=torch.bfloat16))


def cpu_layout(ids, first, count):
    # Model the kernel's unsigned rank comparison, including duplicate routes.
    values = ids.flatten().long()
    keys = ((values-first)*64+torch.arange(len(values))) & 0xffffffff
    local = (values >= first) & (values < first+count)
    ranks = (keys[None, :] < keys[:, None]).sum(1)
    ranks[~local] = -1
    groups = torch.bincount(values[local]-first, minlength=count)
    return ranks, groups


def cpu_test():
    cases = 0
    for t, e in ((6, 8), (6, 16), (6, 32), (6, 64), (6, 384), (5, 8), (5, 128)):
        for x, ids, p, down, shared in samples(t, e, 18):
            for first, count in ((0, e), (0, e//2), (e//2, e//2)):
                idx, grp = cpu_layout(ids, first, count)
                selected = ((ids >= first) & (ids < first+count)).flatten()
                order = ids.flatten()[selected].argsort(stable=True)
                assert torch.equal(idx[selected][order], torch.arange(len(order)))
                assert torch.equal(selected, idx >= 0)
                assert int(grp.sum()) == len(order)
                routed = torch.zeros_like(down)
                routed[selected] = down[idx[selected]]
                prod = routed.float().reshape(t, -1, 5120)*p.bfloat16().float()[..., None]
                acc = torch.zeros_like(shared, dtype=torch.float32)
                for j in range(prod.size(1)):
                    acc.add_(prod[:, j])
                y = acc.bfloat16()+shared
                assert torch.equal(y, (acc.bfloat16().float()+shared.float()).bfloat16())
                cases += 1
    report(cpu_test=True, cases=cases)


def native_dispatch(n, x, ids, e, first, count):
    return n.npu_moe_init_routing_v2(
        x, ids, active_num=ids.numel(), expert_num=e, expert_tokens_num_type=1,
        expert_tokens_num_flag=True, active_expert_range=[first, first+count], quant_mode=1)


def native_combine(n, down, idx, p, shared, invalid):
    if invalid is not None:
        p = p.masked_fill(invalid, 0)
    return n.npu_moe_token_unpermute(down, idx.abs(), probs=p.bfloat16())+shared


def check_output(args, n, data, result, t, e, first, count, trial, graph):
    x, ids, p, down, shared = data
    q, idx, grp, scale, out = (v.detach().cpu() for v in result)
    qref, iref, gref, sref = (v.cpu() for v in native_dispatch(n, x, ids, e, first, count))
    ix, groups = cpu_layout(ids.cpu(), first, count)
    info = dict(t=t, e=e, first=first, count=count, trial=trial, graph=graph)
    if not torch.equal(grp, groups) or not torch.equal(idx, ix):
        report(**info, ids=ids.cpu().tolist(), idx=idx.tolist(), want=ix.tolist(),
               grp=grp.tolist(), want_groups=groups.tolist())
        raise RuntimeError("incorrect custom row map")
    mask = idx >= 0
    if not torch.equal(gref, groups):
        raise RuntimeError(f"native count mismatch {info} {gref} {groups}")
    i0, i1 = idx[mask].long(), iref[mask].long()
    qdiff = q[i0].float()-qref[i1].float()
    sdiff = scale[i0].float()-sref[i1].float()
    # Canonicalize possible differences in within-expert sort order.
    ref_down = torch.full_like(down.cpu(), float("nan"))
    ref_down[i1] = down.cpu()[i0]
    invalid = (~mask).view_as(ids).to(x.device)
    ref = native_combine(n, ref_down.to(x.device), iref.to(x.device), p, shared, invalid).cpu()
    diff = out.float()-ref.float()
    result = dict(**info, active=int(mask.sum()), order=int((i0 != i1).sum()),
                  q=int((qdiff != 0).sum()), scale=int((sdiff != 0).sum()),
                  out=int((diff != 0).sum()), finite=bool(torch.isfinite(out).all()),
                  max_q=qdiff.abs().max().item() if qdiff.numel() else 0,
                  max_scale=sdiff.abs().max().item() if sdiff.numel() else 0,
                  max_out=diff.abs().max().item())
    bad = bool(result["q"] or result["scale"] or result["out"] or not result["finite"])
    if bad or args.verbose or trial == 0:
        report(**result)
    if bad and args.strict:
        raise RuntimeError("A3 routing kernels failed comparison")
    return int(bad)


def exercise(args, n, dev, t, e, first, count):
    op = torch.ops.lx_a3_moe
    data = [z.to(dev) for z in next(samples(t, e, 1))]
    x, ids, p, down, shared = data

    def run():
        q, idx, groups, scales = op.dispatch(x, ids, first, count)
        return q, idx, groups, scales, op.combine(down, idx, p, shared)

    failures = check_output(args, n, data, run(), t, e, first, count, 0, False)
    if args.smoke:
        return failures
    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        for _ in range(3):
            run()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            result = run()
        for j, inputs in enumerate(samples(t, e, args.trials)):
            for a, b in zip(data, inputs):
                a.copy_(b)
            graph.replay()
            failures += check_output(args, n, data, result, t, e, first, count, j, True)
        stream.synchronize()
    torch.npu.current_stream().wait_stream(stream)
    if args.bench:
        from bench import timing
        for a, b in zip(data, next(samples(t, e, 1))):
            a.copy_(b)
        nidx = native_dispatch(n, x, ids, e, first, count)[1]
        cidx = op.dispatch(x, ids, first, count)[1]
        def native_tail():
            invalid = None if count == e else (ids >= count if first == 0 else ids < first)
            return native_combine(n, down, nidx, p, shared, invalid)
        for which, fn in (
            ("dispatch_native", lambda: native_dispatch(n, x, ids, e, first, count)),
            ("dispatch_a3", lambda: op.dispatch(x, ids, first, count)),
            ("combine_native", native_tail),
            ("combine_a3", lambda: op.combine(down, cidx, p, shared)),
        ):
            result = timing(fn, warm=3, n_sample=13, reps=5, unroll=24)
            report(t=t, e=e, first=first, count=count, op=which, **result)
    return failures


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", type=int)
    ap.add_argument("--trials", type=int, default=12)
    ap.add_argument("--shapes", nargs="+", default=["6:16", "5:8", "6:384", "5:128"])
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--no-ep", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(8031)
    if args.cpu:
        return cpu_test()
    if args.device is None:
        ap.error("--device is required on NPU")
    import torch_npu as n
    torch.npu.set_device(args.device)
    dev = f"npu:{args.device}"
    torch.ops.load_library(str(Path(__file__).resolve().parent/"a3build"/"liblx_a3_moe.so"))
    failures = 0
    for shape in args.shapes:
        t, e = map(int, shape.split(":"))
        choices = [(0, e)]
        if not args.no_ep:
            choices.extend([(0, e//2), (e//2, e//2)])
        for first, count in choices:
            failures += exercise(args, n, dev, t, e, first, count)
    report(failures=failures, shapes=args.shapes, trials=args.trials)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
