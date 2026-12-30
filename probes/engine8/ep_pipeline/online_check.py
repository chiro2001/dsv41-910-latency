"""Audit request-derived EP8 scheduler outputs before measuring 40-launch graphs."""
import argparse
import ctypes as c
import json
import os
from pathlib import Path
import numpy as np
import torch
import torch_npu  # noqa: F401

from online_data import inputs, read


def library(path):
    f = c.CDLL(str(path.resolve(strict=True))).launch_plan
    f.argtypes = [c.c_void_p]*4 + [c.c_int]
    f.restype = None
    return f


def main(args):
    if not __debug__ or os.getenv('TASK_QUEUE_ENABLE') != '0' or torch.npu.device_count() != 1:
        raise RuntimeError('Expected one visible device with TASK_QUEUE_ENABLE=0')
    torch.npu.set_device(0)
    if '910_93' not in torch.npu.get_device_name(0):
        raise RuntimeError('Expected a 910C')
    stream = torch.npu.Stream()
    torch.npu.set_stream(stream)
    raw, expected = inputs(*read(args))
    x = torch.from_numpy(raw.copy()).npu()
    data = x[0].clone()
    out = torch.full_like(data, -1)
    ticks = torch.zeros((40, 6, 16), device='npu', dtype=torch.int64)
    graphs = []
    for name in ('online', 'online_ticks'):
        f = library(args.lib/(name+'.so'))
        for pre in range(2):
            def run():
                for j in range(40):
                    f(stream.npu_stream, data[j].data_ptr(), out[j].data_ptr(), ticks[j].data_ptr(), pre)
            run()
            g = torch.npu.NPUGraph()
            with torch.npu.graph(g, stream=stream):
                run()
            graphs.append(g)
    timing, samples = [[], []], [[], []]
    for k, gold in enumerate(expected):
        data.copy_(x[k])
        for mode, g in enumerate(graphs):
            out.fill_(-1)
            ticks.zero_()
            g.replay()
            observed = out.cpu().numpy()
            if not np.array_equal(observed, gold):
                j, col = np.argwhere(observed != gold)[0]
                raise AssertionError((mode, k, j, col, observed[j, col], gold[j, col]))
            if mode >= 2:
                a = ticks.cpu().numpy()
                assert a[..., 0].min() > 0 and np.all(np.diff(a[..., :6]) >= 0) and not a[..., 6:].any()
                samples[mode-2].append(np.diff(a[..., :6], axis=-1))
        events = [[], []]
        for it in range(args.pairs+1):
            order = [0, 1] if (k+it)%2 else [1, 0]
            for mode in order+order[::-1]:
                a, b = (torch.npu.Event(enable_timing=True) for _ in range(2))
                a.record()
                graphs[mode].replay()
                b.record()
                if it:
                    events[mode].append((a, b))
        stream.synchronize()
        for mode, bag in enumerate(events):
            timing[mode].append(float(np.median([a.elapsed_time(b)*1000/40 for a,b in bag])))
    report = dict(rows=len(raw)*40, verified=len(raw)*160, us=timing, stages=[])
    for block in samples:
        dt = np.stack(block)
        report['stages'].append([np.percentile(dt[:, :, s], [50, 95], axis=(0, 1, 2)).tolist()
                                 for s in (slice(1), slice(1, 6))])
    print(report['verified'], 'checks. Median us, P95 us', np.percentile(timing, [50,95], axis=1),
          'stage ticks by lane', report['stages'], flush=True)
    with args.result.open('x') as f:
        json.dump(report, f, allow_nan=False)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--calibration', nargs='+', type=Path, required=True)
    p.add_argument('--workload', type=Path, required=True)
    p.add_argument('--lib', type=Path, required=True)
    p.add_argument('--result', type=Path, required=True)
    p.add_argument('--pairs', type=int, choices=range(1, 17), default=3)
    main(p.parse_args())
