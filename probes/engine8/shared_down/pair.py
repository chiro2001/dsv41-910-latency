"""Replay T6 shared activations with matched projection variants and CANN references."""
import json
from pathlib import Path
import random
import statistics
import sys

import torch
import torch_npu as n

ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT),str(ROOT/'runner'),str(ROOT/'deploy/ascend')]
from moe.fast_moe import load_custom, _w8
from share8 import _pack
from micro910 import share_modes


@torch.inference_mode()
def check(stream,seed,grid):
    t=6
    torch.manual_seed(seed)
    rng=random.Random(seed)
    gen=torch.Generator(device='npu').manual_seed(seed)
    banks=[]
    for _ in range(40):
        w,s=_w8(5120,576,'npu:0',gen)
        v,r=_w8(288,5120,'npu:0',gen)
        banks.append((w,s,s.float(),_pack(w,32),v,r,_pack(v,256)))
    x=torch.randn(40,t,5120,device='npu',dtype=torch.bfloat16)
    def run(name,u,d):
        rows=[]
        for z,(w,s,sw,up,v,r,down) in zip(x,banks):
            q,sx=n.npu_dynamic_quant(z)
            if u==0:
                raw=n.npu_quant_matmul(q,w,s,output_dtype=torch.int32)
            elif name in ('up','both'):
                raw=torch.ops.lxr_d84.up(q,up,u)
            else:
                raw=torch.ops.lxr_share8.up(q,up,u)
            mid,sm=torch.ops._C_ascend.npu_dequant_swiglu_quant(
                x=raw,weight_scale=sw,activation_scale=sx,activate_left=True,
                quant_mode=1,swiglu_mode=1,clamp_limit=10.)
            if d==0:
                y=n.npu_quant_matmul(mid,v,r,pertoken_scale=sm,output_dtype=torch.bfloat16)
            elif name in ('down','both'):
                y=torch.ops.lxr_d84.down(mid,down,r,sm,d)
            else:
                y=torch.ops.lxr_share8.down(mid,down,r,sm,d,None)
            rows.append((raw,mid,sm,y))
        return rows
    cases=share_modes(grid)
    reference=cases[0]
    graphs={}
    for key in cases:
        run(*key)
        stream.synchronize()
        g=torch.npu.NPUGraph()
        with torch.npu.graph(g,stream=stream):
            outputs=run(*key)
        graphs[key]=(g,outputs)
    us={k:[] for k in cases}
    checked=0
    for j in range(-4,32):
        x.normal_(std=(1.,.02,3.,12.)[j%4])
        rng.shuffle(cases)
        events={}
        for key in cases:
            a,b=torch.npu.Event(enable_timing=True),torch.npu.Event(enable_timing=True)
            a.record()
            graphs[key][0].replay()
            b.record()
            events[key]=(a,b)
        stream.synchronize()
        if j<0:
            continue
        for key,(a,b) in events.items():
            us[key].append(a.elapsed_time(b)*1000/len(banks))
        # Compress 40 independent layers into four exact comparisons per case.
        ref=[torch.stack(v) for v in zip(*graphs[reference][1])]
        assert all(torch.isfinite(v).all() for v in ref)
        for key,(_,rows) in graphs.items():
            if key==reference:
                continue
            for i,col in enumerate(zip(*rows)):
                out=torch.stack(col)
                expected,actual=ref[i].view(torch.uint8),out.view(torch.uint8)
                if not torch.equal(expected,actual):
                    raise RuntimeError((j,key,i,int((expected!=actual).sum())))
        checked+=sum(v.numel() for v in ref)
    for key in share_modes(grid):
        name,u,d=key
        values=us[key]
        print(json.dumps(dict(path=name,grid=grid,up=u,down=d,seed=seed,layers=len(banks),checked=checked,
                              median_us=statistics.median(values),us=values),allow_nan=False),flush=True)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    if torch.npu.device_count()!=1:
        raise RuntimeError('Expected one visible NPU')
    torch.npu.set_device(0)
    torch.npu.config.allow_internal_format=True
    load_custom()
    torch.ops.load_library(str(ROOT/'qkv/build/share8.so'))
    torch.ops.load_library(str(Path(__file__).resolve().parent/'build/op.so'))
    s=torch.npu.Stream()
    s.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(s):
        check(s,14929,int(sys.argv[1]))
