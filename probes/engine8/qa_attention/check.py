"""Compare T6 projection and attention graph variants on one DIE."""
import argparse
import ctypes as c
import json
import os
import random
from pathlib import Path
from statistics import mean, median

import torch
import torch_npu  # noqa: F401


class Finish(c.Structure):
    _fields_ = ([(k, c.c_uint64) for k in 'kg cos sin lut cache xy wb qout'.split()] +
                [(k, c.c_int32) for k in 'cs ss st np block width'.split()] +
                [('ps', c.c_int64), ('rs', c.c_int64)])


class Attention(c.Structure):
    _fields_ = [('p', c.c_void_p * 17)] + [
        (k, c.c_int32) for k in 'cap pages ws np st cs ss'.split()]


def load(lib, symbol, params):
    fn = getattr(c.CDLL(str(Path(__file__).with_name(lib).resolve())), symbol)
    fn.argtypes = params
    fn.restype = None
    return fn


def measure(args, ratio, sparse, stream):
    layers, page_count = args.layers, 24
    gen = torch.Generator(device='npu').manual_seed(args.seed)
    cpu = torch.Generator().manual_seed(args.seed)
    rng = random.Random(args.seed)
    bf = torch.bfloat16
    ptrlist = c.POINTER(c.c_void_p)
    signature = [
        c.c_void_p, c.c_int, c.c_int, c.c_int, ptrlist, Finish, Attention, c.c_int, c.c_int]
    retire_stage = args.retire or args.token or args.early_kv
    control = 'retire.so' if retire_stage else 'projection.so'
    base = load('qb_token.so' if args.early_kv else control, 'launch_projection', signature)
    if args.early_kv:
        candidate = load('qb_early_kv.so', 'launch_projection', signature)
    elif args.token:
        candidate = load('qb_token.so', 'launch_projection', signature)
    elif args.retire or args.mhc_no_l2:
        lib = 'retire_mhc_no_l2.so' if args.retire else 'mhc_no_l2.so'
        candidate = load(lib, 'launch_projection', signature)
    elif args.history:
        candidate = load('history.so', 'launch_projection', signature)
    else:
        candidate = base
    attend = load('attention.so', 'attn6v1_lx_' + ('sparse' if sparse else 'prefix'),
                  [c.c_void_p] + [c.c_int] * 8 + [ptrlist])

    def buf(dtype, *shape):
        return torch.zeros((layers, *shape), device='npu', dtype=dtype)

    def rand(*shape, dtype=bf, scale=1.):
        x = torch.randn((layers, *shape), device='npu', generator=gen)
        return (x * scale).to(dtype)

    def fp(*shape, scale=1.):
        return rand(*shape, dtype=torch.float, scale=scale)

    def weight(*shape):
        return buf(torch.int8, *shape).random_(-45, 46, generator=gen)

    h = 5120
    lut = torch.cat([(torch.arange(64, dtype=torch.int32) ^ 1) * 4,
                     torch.tensor([-1., 1.] * 32).view(torch.int32)]).npu()
    ids, tags = buf(torch.int32, 36), buf(torch.int32, 36)
    # Pointer indices match the shared projection ABI in join.asc.
    inputs = {
        0: buf(bf, 6, h), 1: rand(6, 4, h), 2: fp(6, 4), 3: fp(6, 4), 4: fp(6, 4, 4),
        5: fp(24, 20480, scale=.003), 6: fp(3), 7: fp(24), 8: rand(h),
        17: weight(19, 160, 96, 32), 19: rand(1792, scale=.001),
        23: rand(72, h, dtype=torch.float16, scale=.1), 24: fp(48, h), 25: fp(36),
        26: ids, 27: tags, 28: fp(6, 6), 29: rand(6, h), 31: rand(1280),
        32: weight(8, 512 * 1280)}
    kg, wb, cos, sin = rand(512), rand(4096, scale=.004), fp(6, 64), fp(6, 64)
    seq, counts, xy = buf(torch.int32, 8), buf(torch.int32, 8), buf(torch.int32, 6, 2)
    table = torch.stack([torch.randperm(page_count, dtype=torch.int32, generator=cpu)
                         for _ in range(layers)]).npu()
    ct = table.flip([1]).contiguous()
    compressed = rand(6, 512, 512) if sparse else rand(page_count, 128 // ratio, 512)
    sink = fp(8)
    cache = rand(page_count, 128, 512)

    def refresh(step):
        if step < 0:
            end = [135, 127, 128, 513 if sparse or ratio == 2 else 511,
                   2050 if sparse else 259, 2425 if sparse else 353][step + 6]
        else:
            end = rng.randrange(2048, 2560) if sparse else rng.randrange(131, 513)
        seq.fill_(end)
        pos = torch.arange(end - 6, end, dtype=torch.int32).repeat(layers, 1).npu()
        xy[:, :, 0].copy_(table.gather(1, (pos // 128).long()))
        xy[:, :, 1].copy_(pos % 128)
        if sparse:
            n = [min(512, (end - 5 + t) // ratio) for t in range(6)]
            if step == -3:
                n = [0, 1, 15, 16, 31, 32]
            counts[:, :6].copy_(torch.tensor(n, dtype=torch.int32).repeat(layers, 1))
        row = torch.arange(36, dtype=torch.int32)
        mask = (row + torch.arange(layers)[:, None] * 7 + step * 3) % 8
        ids.copy_(row.repeat(layers, 1).masked_fill(mask < (0 if step == -6 else 8 if step == -5 else 7), -1))
        tags.copy_((((mask * 13 + row) % 48) << 8).int())
        inputs[29].normal_(generator=gen)

    refresh(-6)
    graphs = []
    paired = args.history or args.mhc_no_l2 or retire_stage
    variants = [(paired, base), (True, candidate)]
    if retire_stage:
        # Check the new prefetch stage against the original joined path in warmup.
        variants.append((True, load('projection.so', 'launch_projection', signature)))
    for joined, project in variants:
        outs = {
            9: buf(bf, 6, 4, h), 10: buf(bf, 6, h),
            11: buf(torch.float, 192 + 6 * (20480 + 640 + 2560)),
            15: buf(torch.int8, 6, h), 18: buf(torch.int32, 6, 1792), 30: buf(bf, 6, h),
            33: buf(bf, 6, 1280), 34: buf(torch.int8, 6, 1280), 35: buf(torch.float, 6),
            36: buf(torch.int32, 6, 4096), 37: buf(bf, 6, 4096),
            38: cache.clone(), 39: buf(bf, 6, 8, 512)}
        scratch = (buf(torch.float, 6, 2, 8, 512), buf(bf, 6, 2, 8, 512), buf(torch.float, 6, 2, 8, 512))
        calls = []
        for i in range(layers):
            desc = Finish(kg[i].data_ptr(), cos[i].data_ptr(), sin[i].data_ptr(), lut.data_ptr(),
                          outs[38][i].data_ptr(), xy[i].data_ptr(), wb[i].data_ptr(),
                          outs[37][i].data_ptr(), 64, 64, 2, page_count, 128, 4, 128 * 512, 512)
            ptrs = (c.c_void_p * 37)()
            for j, tensor in {**inputs, **outs}.items():
                if j < 37:
                    ptrs[j] = tensor[i].data_ptr()
            p = (c.c_void_p * 17)()
            data = [outs[37][i], outs[38][i], sink[i], seq[i], *(z[i] for z in scratch),
                    outs[39][i], table[i], compressed[i], ct[i], None,
                    compressed[i] if sparse else None, counts[i] if sparse else None, cos[i], sin[i], lut]
            for j, tensor in enumerate(data):
                if tensor is not None:
                    p[j] = tensor.data_ptr()
            meta = (128 * page_count, page_count, 128 * 512, page_count, 128 // ratio * 512, 64, 64)
            calls.append((project, (stream.npu_stream, 6, 4, 3 if i % 10 == 2 else 2,
                                    ptrs, desc, Attention(p, *meta), ratio if joined else 0, int(sparse))))
            if not joined:
                calls.append((attend, (stream.npu_stream, ratio, *meta, p)))
        for fn, params in calls:
            fn(*params)
        stream.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            for fn, params in calls:
                fn(*params)
        graphs.append((graph, outs, scratch, calls))

    def check(step, mode=1):
        for key, x in graphs[0][1].items():
            y = graphs[mode][1][key]
            # Only the four live regions of the mHC scratch array are defined.
            parts = [(0, 24), (32, 96), (128, 24), (160, 6)] if key == 11 else [(0, x.size(1))]
            for first, length in parts:
                a, b = [t.narrow(1, first, length).contiguous().view(torch.uint8) for t in (x, y)]
                if not torch.equal(a, b):
                    detail = (ratio, sparse, step, key, first, int((a != b).sum()))
                    if mode == 2:
                        label = 'token vs original' if args.early_kv else 'retire vs original'
                        raise AssertionError((label, *detail))
                    raise AssertionError(detail)

    times = [[], []]
    positions = [[], []]
    for step in range(-6, args.repeat):
        refresh(step)
        if retire_stage and step < 0:
            graphs[2][0].replay()
        # Preserve the original RNG sequence. In balanced mode both graphs
        # see the same sequence, once per position, before reading any timer.
        order = rng.sample([0, 1], 2)
        if args.balanced:
            order = [step % 2, 1 - step % 2]
        orders = [order, order[::-1]] if args.balanced else [order]
        events = []
        for replay_order in orders:
            for pos, mode in enumerate(replay_order):
                a, b = (torch.npu.Event(enable_timing=True) for _ in range(2))
                a.record()
                graphs[mode][0].replay()
                b.record()
                events.append((mode, pos, a, b))
        stream.synchronize()
        check(step)
        if retire_stage and step < 0:
            check(step, 2)
        if step >= 0:
            samples = [[], []]
            for mode, pos, a, b in events:
                value = a.elapsed_time(b) * 1000 / layers
                samples[mode].append(value)
                positions[pos].append(value)
            for mode in (0, 1):
                times[mode].append(mean(samples[mode]))
    old, new = times
    if args.balanced:
        stats = {
            "schedule": "ABBA_or_BAAB", "replays_per_input": 4,
            "first_second_us": [mean(group) for group in positions],
            "median_saved_us": median(a-b for a, b in zip(old, new)),
        }
    else:
        stats = {}
    if args.early_kv:
        return dict(ratio=ratio, sparse=sparse, layers=layers, pairs=args.repeat,
                    history_stage='qb_retire', token_us=mean(old), early_kv_us=mean(new),
                    median_us=[median(old), median(new)], mean_saved_us=mean(old) - mean(new),
                    wins=sum(b < a for a, b in zip(old, new)), **stats)
    if args.token:
        return dict(ratio=ratio, sparse=sparse, layers=layers, pairs=args.repeat,
                    history_stage='qb_retire', retire_us=mean(old), token_us=mean(new),
                    median_us=[median(old), median(new)], mean_saved_us=mean(old) - mean(new),
                    wins=sum(b < a for a, b in zip(old, new)), **stats)
    if args.retire or args.mhc_no_l2:
        return dict(ratio=ratio, sparse=sparse, layers=layers, pairs=args.repeat,
                    history_stage='qb_retire' if args.retire else 'none',
                    mhc_default_us=mean(old), mhc_no_l2_us=mean(new), median_us=[median(old), median(new)],
                    wins=sum(b < a for a, b in zip(old, new)), **stats)
    if args.history:
        return dict(ratio=ratio, sparse=sparse, layers=layers, pairs=args.repeat,
                    joined_us=mean(old), history_us=mean(new), median_us=[median(old), median(new)],
                    wins=sum(b < a for a, b in zip(old, new)), **stats)
    return dict(ratio=ratio, sparse=sparse, layers=layers, pairs=args.repeat,
                separate_us=mean(old), joined_us=mean(new), median_us=[median(old), median(new)],
                wins=sum(b < a for a, b in zip(old, new)), **stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layers", type=int, default=30, choices=range(1, 41))
    parser.add_argument("--repeat", type=int, default=48)
    variant = parser.add_mutually_exclusive_group()
    variant.add_argument("--history", action="store_true", help="compare joined kernels with and without SWA prefetch")
    variant.add_argument("--mhc-no-l2", action="store_true", help="vary only the packed mHC weight cache hint")
    variant.add_argument("--retire", action="store_true", help="vary the same hint with SWA reads after Q_B")
    variant.add_argument("--token", action="store_true", help="compare token handoff to retire with default packed mHC caching")
    variant.add_argument("--early-kv", action="store_true",
                         help="compare early SWA and compressed KV loads to the same token handoff")
    parser.add_argument("--balanced", action="store_true",
                        help="run both orders on each input and average the two samples per graph")
    parser.add_argument("--seed", type=int, default=175)
    opts = parser.parse_args()
    if opts.balanced and opts.repeat % 2:
        parser.error("--balanced requires an even number of input pairs.")
    if opts.repeat < 2 or os.environ.get("TASK_QUEUE_ENABLE") != "0" or torch.npu.device_count() != 1:
        parser.error("Use one visible device, TASK_QUEUE_ENABLE=0 and at least two pairs.")
    torch.set_num_threads(1)
    torch.npu.set_device(0)
    s = torch.npu.Stream()
    with torch.inference_mode(), torch.npu.stream(s):
        for r in (2, 1):
            for sp in (False, True):
                print(json.dumps(measure(opts, r, sp, s)), flush=True)
