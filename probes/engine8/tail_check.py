"""Compare T5/T6 NPU graph replays to vLLM-Ascend 0.35 gather and sum."""
import json
import random
import statistics

import torch
import torch_npu

from tail910 import compatible, lookup, project


@torch.inference_mode()
def check(n, stream):
    seed = 58123+n
    torch.manual_seed(seed)
    rng = random.Random(seed)
    x = torch.empty(n,4,5120,dtype=torch.bfloat16,device='npu').normal_()
    p = torch.empty(n,4,dtype=torch.float32,device='npu').uniform_()
    rows = 8192
    tables = [torch.randn((rows,1,1,width), device='npu',dtype=torch.float32)[...,:64]
              for width in (64,128)]
    rounds, repeats = 64, 32

    def head_native():
        return (p.unsqueeze(-1)*x.float()).sum(-2).to(x.dtype)

    def head_fused():
        return project(x,p)

    def gather_native():
        idx = pos.long().reshape(-1,1,1,1).expand(n,1,1,64)
        for src, dst in zip(tables,ref):
            torch.gather(src,0,idx,out=dst)
        return ref

    def gather_fused():
        lookup(pos,*tables,*out)
        return out

    for dtype in [torch.int64,torch.int32]:
        pos = torch.arange(n,dtype=dtype,device='npu')
        ref, out = [[torch.empty((n,1,1,64),dtype=torch.float32,device='npu') for _ in tables] for _ in range(2)]
        assert compatible(pos,*tables,*out)
        assert not compatible(pos,*tables,out[0][:1],out[1])
        assert not compatible(pos.float(),*tables,*out)
        jobs = dict(native_gather=gather_native, fused_gather=gather_fused)
        if dtype == torch.int64:
            jobs.update(native_head=head_native, fused_head=head_fused)
        graphs, outputs, events = {}, {}, {}
        for name, op in jobs.items():
            op()
            stream.synchronize()
            graphs[name] = g = torch.npu.NPUGraph()
            with torch.npu.graph(g,stream=stream):
                outputs[name] = [op() for _ in range(repeats)]
            events[name] = (torch.npu.Event(enable_timing=True),torch.npu.Event(enable_timing=True))
        samples = {k:[] for k in jobs}
        order = list(jobs)
        head = rope = 0
        for turn in range(-4,rounds):
            indices = [0,rows-1,0,rows-1] + [rng.randrange(rows) for _ in range(n-4)]
            if turn%2:
                indices = [rng.randrange(rows) for _ in range(n)]
            pos.copy_(torch.tensor(indices,dtype=dtype))
            x.normal_(std=(.03,1.,3.,9.)[turn%4])
            if turn%2:
                p.normal_()
            else:
                p.uniform_()
            if turn%8 == 0:
                # Opposite terms and exact ties expose a changed reduction order.
                p.fill_(1.)
                x[:,2].copy_(-x[:,0])
                x[:,1].mul_(2**-11)
                x[:,3].mul_(2**-16)
            rng.shuffle(order)
            for name in order:
                a,b = events[name]
                a.record()
                graphs[name].replay()
                b.record()
            stream.synchronize()
            if turn < 0:
                continue
            for name in order:
                a,b = events[name]
                samples[name].append(a.elapsed_time(b)*1e3/repeats)
            for native, actual in zip(ref,out):
                if not torch.equal(native.cpu(),actual.cpu()):
                    raise RuntimeError(('gather mismatch',n,turn,dtype))
                rope += native.numel()
            if dtype == torch.int64:
                j = turn%repeats
                native = outputs['native_head'][j].cpu()
                actual = outputs['fused_head'][j].cpu()
                if not torch.equal(native,actual):
                    raise RuntimeError(('head mismatch',n,turn,int((native!=actual).sum())))
                head += native.numel()
        print(json.dumps(dict(tokens=n, dtype=str(dtype), seed=seed, replays=rounds, repeats=repeats,
                              checked_head=head, checked_rope=rope, us=samples,
                              median_us={k:statistics.median(v) for k,v in samples.items()}),
                         separators=(',',':'),allow_nan=False), flush=True)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    torch.npu.set_device(0)
    with torch.npu.stream(stream:=torch.npu.Stream()):
        for tokens in (5,6):
            check(tokens,stream)
