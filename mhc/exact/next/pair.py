"""Interleave independent graph timings to reduce drift across implementations."""
import argparse
import json
from pathlib import Path
import statistics
import torch
from ... import mhc910 as m
from .. import initialize as initialize_204, fused_mhc as dynamic
from ..probe import Stats, sample, capture
from . import initialize as initialize_next, fused_mhc as asynchronous


def static(*a):
    return torch.ops.lxr_mhc910_pair.forward(*a,m.NORM_EPS,m.HC_EPS,m.ITERS,204)[:5]


def timing(graph,unroll,iters):
    start,end=torch.npu.Event(enable_timing=True),torch.npu.Event(enable_timing=True)
    start.record()
    for _ in range(iters): graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end)*1000/(unroll*iters)


@torch.inference_mode()
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--tokens',default='6,5')
    ap.add_argument('--rounds',type=int,default=16)
    ap.add_argument('--unroll',type=int,default=80)
    ap.add_argument('--iters',type=int,default=12)
    args=ap.parse_args()
    import torch_npu
    torch.npu.set_device(0)
    torch.set_num_threads(1)
    initialize_204()
    initialize_next()
    torch.ops.load_library(str(Path(__file__).resolve().parents[1]/'build/next/mhc910_pair.so'))
    for t in map(int,args.tokens.split(',')):
        a=tuple(z.npu() for z in sample(t,0))
        functions={'native':m.native_mhc,'204':dynamic,'static':static,'next':asynchronous}
        trials={tag:capture(lambda fn=fn:fn(*a),args.unroll) for tag,fn in functions.items()}
        checks={tag:Stats() for tag in functions}
        durations={tag:[] for tag in functions}
        for i in range(args.rounds):
            cpu=sample(t,i+5)
            for dst,src in zip(a,cpu): dst.copy_(src)
            ref=m.native_mhc(*a)
            for tag,(g,out) in trials.items():
                g.replay()
                torch.npu.synchronize()
                checks[tag].update(out,ref,i)
                if any(checks[tag].bad.values()):
                    checks[tag].report(t,tag,'paired')
                    raise AssertionError((tag,i))
            order=list(trials)
            offset=i%len(order)
            for tag in order[offset:]+order[:offset]:
                durations[tag].append(timing(trials[tag][0],args.unroll,args.iters))
        for tag,values in durations.items():
            checks[tag].report(t,tag,'paired')
            delta=[a-b for a,b in zip(values,durations['204'])]
            print(json.dumps(dict(t=t,variant=tag,median_us=statistics.median(values),
                                  median_delta_vs_204_us=statistics.median(delta),
                                  beats_204=sum(d<0 for d in delta),samples=values)),flush=True)


if __name__=='__main__':
    main()
