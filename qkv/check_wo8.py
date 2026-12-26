"""Check the installed DSv4.1 Wo entry points and queued kernels on one shard.

The layers below supply weights, without a model, TP reductions or HCCL.
"""
import argparse
import json
import os
import random
import statistics
from types import SimpleNamespace as NS

import torch
import torch_npu as n
import wo910
from cores910 import device_topology


def layer(nz, gen, mixed):
    from vllm_ascend.attention.dsa_v1 import AscendDSAImpl
    from vllm_ascend.ops.linear import AscendUnquantizedLinearMethod

    def weight(shape):
        w = (torch.randn(shape, device='npu', generator=gen) * shape[1]**-.5).bfloat16()
        return n.npu_format_cast(w, 29) if nz or (mixed and len(shape) == 2) else w

    a = NS(weight=weight((1, 4096, 1024)), bias=None)
    b = NS(weight=weight((5120, 1024)), bias=None, quant_method=AscendUnquantizedLinearMethod())
    impl = NS(wo_a=a, wo_b=b, n_local_groups=1, support_fp8_attention=False)
    impl._wo_a_bmm = lambda x: AscendDSAImpl._wo_a_bmm(impl, x)
    attn = NS(v41_impl=NS(), wo_a=a, wo_b=b, dsa_attn=NS(dsa_attn=NS(impl=impl)))
    ref_a, ref_b = impl._wo_a_bmm, b.quant_method.apply
    assert wo910.bind(attn) and not wo910.bind(attn)
    assert (int(n.get_npu_format(a.weight)) not in (0, 2)) == nz
    assert (int(n.get_npu_format(b.weight)) not in (0, 2)) == (nz or mixed)
    return (ref_a, impl._wo_a_bmm), (lambda x: ref_b(b, x), lambda x: b.quant_method.apply(b, x, None))


@torch.inference_mode()
def validate(stream, nz, mixed=False, strict=True):
    seed = 6202 + int(nz) + 2 * int(mixed)
    rng = random.Random(seed)
    gen = torch.Generator(device='npu').manual_seed(seed)
    wo910._layouts.clear()
    wo910._rejected.clear()
    for s in (*wo910._layers.values(), *wo910._paths.values()):
        s.clear()
    layers = [layer(nz, gen, mixed) for _ in range(40)]
    (a0, a1), (b0, b1) = layers[0]
    for h in (wo910._seen_a, wo910._seen_b, wo910._captured_a, wo910._captured_b):
        h.clear()
    for t in (4, 7):
        x = torch.randn((t, 1, 4096), generator=gen, device='npu').bfloat16()
        y = a0(x)
        assert torch.equal(a1(x).cpu(), y.cpu())
        assert torch.equal(b1(y[:, 0]).cpu(), b0(y[:, 0]).cpu())
    assert not wo910._seen_a and not wo910._seen_b
    for t in (6, 5):
        x = torch.randn((40, t, 1, 4096), generator=gen, device='npu').bfloat16()

        def run(which):
            out = []
            for i, (a, b) in enumerate(layers):
                y = a[which & 1](x[i])
                out.append((y, b[which >> 1](y.reshape(t, 1024))))
            return out

        graphs = []
        for k in range(4):
            run(k)
            stream.synchronize()
            g = torch.npu.NPUGraph()
            with torch.npu.graph(g, stream=stream):
                values = run(k)
            graphs.append((g, values))
        coverage = wo910.coverage()
        for side, seen, captured in [('a', wo910._seen_a, wo910._captured_a),
                                     ('b', wo910._seen_b, wo910._captured_b)]:
            key = side + str(t)
            counts = coverage['paths'][key]
            assert sum(counts.values()) == 40
            assert counts.get('native', 0) == coverage['rejected'].get(key, 0)
            assert coverage[key] == 40 - counts.get('native', 0)
            assert (t in seen) == (t in captured) == (coverage[key] > 0)
            if strict:
                assert coverage[key] == 40, coverage
        assert sum(coverage['layouts'].values()) == 40
        order = list(range(4))
        samples = [[] for _ in order]
        for i in range(-4, 32):
            x.copy_(torch.randn(x.shape, generator=gen, device='npu').bfloat16())
            rng.shuffle(order)
            events = {}
            for k in order:
                a, b = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
                a.record()
                graphs[k][0].replay()
                b.record()
                events[k] = (a, b)
            stream.synchronize()
            if i < 0:
                continue
            for k, (a, b) in events.items():
                samples[k].append(round(a.elapsed_time(b) * 1000 / len(layers), 5))
            for c in (0, 1):
                ref = torch.stack([row[c] for row in graphs[0][1]]).cpu()
                assert torch.isfinite(ref).all()
                for k in (1, 2, 3):
                    out = torch.stack([row[c] for row in graphs[k][1]]).cpu()
                    assert torch.equal(out, ref), (t, i, k, c, int((ref != out).sum()))
        row = dict(t=t, nz=nz, mixed=mixed, cores=device_topology(0),
                   seed=seed, layers=40, replays=32, capture=True, errors=0,
                   checked=32 * 3 * 40 * t * (1024 + 5120), coverage=coverage,
                   median_us=list(map(statistics.median, samples)))
        if not args.summary_only:
            row['us'] = samples
        print(json.dumps(row), flush=True)


if __name__ == '__main__':
    assert __debug__ and os.environ.get('TASK_QUEUE_ENABLE') == '1'
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cube-budget', choices=(20, 24), type=int)
    parser.add_argument('--mixed', action='store_true', help='also run ND Wo_A with NZ Wo_B')
    parser.add_argument('--mixed-only', action='store_true', help='only ND Wo_A with NZ Wo_B')
    parser.add_argument('--allow-native', action='store_true', help='report any exact native fallback')
    parser.add_argument('--summary-only', action='store_true', help='omit per-replay event times')
    args = parser.parse_args()
    torch.npu.set_device(0)
    if args.cube_budget:
        torch.npu.set_device_limit(0, args.cube_budget, 2 * args.cube_budget)
    torch.npu.config.allow_internal_format = True
    from mhc import mhc910
    mhc910.initialize(custom=False)
    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        if not args.mixed_only:
            for nz in (False, True):
                validate(stream, nz, strict=not args.allow_native)
        if args.mixed or args.mixed_only:
            validate(stream, False, mixed=True, strict=not args.allow_native)
