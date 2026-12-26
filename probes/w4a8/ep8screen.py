"""Screen local EP8 kernels with 0.35 AllGather and the heaviest recorded owner."""
import os
from pathlib import Path
import random
import statistics as st
import sys
import json

import numpy as np
import torch

from check_epworker import model, fused, main, load_custom
from ep_rank import busiest


@torch.inference_mode()
def screen(stream, method, moe, layers, count, seed, rank):
    rng = random.Random(seed)
    gen = torch.Generator(device='npu').manual_seed(seed+10)
    e = moe.num_local_experts
    t, k = (6,6) if e == 48 else (5,3)
    stride = ((t*k+7)//8)*8
    blocks = [model(method,moe,rank,seed+i) for i in range(3)]
    src = np.load(Path(__file__).with_name('routes.npz'))['target128' if e==48 else 'draft128']
    assert count*layers <= len(src)*src.shape[1]
    ids, d, v = busiest(src[:(count*layers+src.shape[1]-1)//src.shape[1]], e*8,8)
    labels = ids.reshape(-1,t,k)[:count*layers].copy()
    labels[labels==e] = -1
    labels = (labels+rank*e)%(e*8)
    tags = torch.tensor(labels,device='npu').view(count,layers,t,k)
    x = torch.empty(layers,t,5120,device='npu',dtype=torch.bfloat16)
    ids = torch.empty(layers,stride,device='npu',dtype=torch.int32)[:, :t*k].view(layers,t,k)
    p = torch.empty(layers,stride,device='npu')[:, :t*k].view(layers,t,k)
    def fresh(j):
        x.normal_(generator=gen)
        p.uniform_(generator=gen)
        p.div_(p.sum(-1,keepdim=True))
        ids.copy_(tags[j%count])
    def run(cfg):
        if cfg:
            return [fused(blocks[i%3], x[i], p[i], ids[i],rank,cfg) for i in range(layers)]
        return [method.apply(blocks[i%3],x[i],p[i],ids[i],None,None).routed_out for i in range(layers)]
    def phase(name, keys):
        order = [()] + keys
        graphs = {}
        fresh(0)
        for cfg in order:
            run(cfg)
            stream.synchronize()
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph, stream=stream):
                outputs = run(cfg)
            graphs[cfg] = graph, outputs
        times = {c: [] for c in graphs}
        checked = 0
        for j in range(-3,count):
            fresh(j)
            rng.shuffle(order)
            events = {}
            for cfg in order:
                a,b = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
                a.record()
                graphs[cfg][0].replay()
                b.record()
                events[cfg] = a,b
            stream.synchronize()
            if j < 0:
                continue
            ref = torch.stack(graphs[()][1]).cpu()
            assert torch.isfinite(ref).all()
            for cfg,(a,b) in events.items():
                times[cfg].append(round(a.elapsed_time(b)*1000/layers, 6))
                if cfg:
                    y = torch.stack(graphs[cfg][1]).cpu()
                    assert torch.equal(y,ref), (name,cfg,j,int((y!=ref).sum()))
            checked += ref.numel()
        for c,v in times.items():
            print(json.dumps(dict(phase=name,modes=c,seed=seed,rank=rank,layers=layers,experts=e,
                                  checked=checked,median=st.median(v),mean=st.mean(v),us=v)),flush=True)
        best = min(keys,key=lambda c: st.mean(times[c]))
        print('best', name, best, 'native', st.mean(times[()]), 'custom', st.mean(times[best]),flush=True)
        return best
    default = 256 if t==6 else 128
    up = phase('up',[(w,512,s,4,8) for w in (64,128,192,256,384,768) for s in (0,2,4,6)])
    down = phase('down',[(up[0],w,up[2],s,8) for w in (256,512,640,1024) for s in (0,2,4,6)])
    end = phase('end',list(dict.fromkeys([(default,512,2,4,8)] + [(*down[:4],s) for s in (4,5,8)])))
    print('selected',e,end,flush=True)


if __name__=='__main__':
    assert __debug__ and os.getenv('TASK_QUEUE_ENABLE')=='1'
    torch.npu.set_device(0)
    torch.npu.config.allow_internal_format=True
    load_custom()
    grid=os.getenv('LX_KERNEL_CORES','24')
    if grid not in ('20','24'):raise ValueError('Expected 20 or 24 compute blocks')
    torch.ops.load_library(str(Path('ep20_op.so' if grid=='20' else 'ep8_op.so').resolve()))
    main(*map(int,sys.argv[1:]),test=screen)
