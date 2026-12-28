"""Synthetic, post-router W4A8/W8A8 single-rank test. Never load a checkpoint."""
import argparse
import json
import os
from pathlib import Path
from functools import partial
import random
from types import SimpleNamespace as NS

import numpy as np
import torch
import torch_npu as n

import share8
from moe.fast_moe import load_custom, _w8

ROOT=Path(__file__).resolve().parents[2]


def pack_bytes(w):
    # -8..7 are exact in FP16. Put the first signed INT4 in bits 0..3.
    # The sign of the second nibble already gives the signed byte in -128..127.
    lo,hi=w.half().view(*w.shape[:-1],-1,2).unbind(-1)
    return ((lo-(lo*.0625).floor()*16)+16*hi).to(torch.int8)


class DummyPacker:
    """Only accelerate test setup. Keep the RNG, weight values and scale biases."""
    def __init__(self):
        self.checked=0
        self.verify=True
        values=torch.arange(-8,8,dtype=torch.int8).tolist()
        pairs=torch.tensor([[x,y] for x in values for y in values],dtype=torch.int8,device='npu')
        self(pairs.reshape(1,16,32))
        self.checked=0

    def __call__(self,w):
        result=pack_bytes(w)
        if self.verify:
            ref=n.npu_convert_weight_to_int4pack(w.view(-1,w.shape[-1]).int()).view(torch.int8)
            if not torch.equal(ref.view_as(result),result):
                raise RuntimeError('Test weight bytes differ from CANN INT4 packing')
            self.checked+=result.numel()
        return result


def shared_layer(gen):
    w,s=_w8(5120,576,'npu',gen)
    v,r=_w8(288,5120,'npu',gen)
    layer=NS(gate_up_proj=NS(weight=w,weight_scale=s,weight_scale_fp32=s.float()),
             down_proj=NS(weight=v,weight_scale=r))
    shared=NS(layer=layer,swiglu_limit=10.)
    return shared,(1,1,share8._pack(w,32),share8._pack(v,256))


def native_shared(shared,x):
    a,b=shared.layer.gate_up_proj,shared.layer.down_proj
    q,sx=n.npu_dynamic_quant(x)
    raw=n.npu_quant_matmul(q,a.weight,a.weight_scale,output_dtype=torch.int32)
    act,sm=share8._swiglu(shared,raw,sx)
    return n.npu_quant_matmul(act,b.weight,b.weight_scale,pertoken_scale=sm,output_dtype=torch.bfloat16)


def paired_shared(shared,x,state,name,modes):
    """Keep the EP8 side stream, quantizer and fused join, switching only W8 work."""
    if name=='overlap':
        if state[:2]!=(1,1) or share8._overlap is not None and share8._overlap.tp:
            raise RuntimeError('Expected EP8 shared path')
        return share8._forward(shared,x,state)
    if name=='cann_side':
        return native_shared(shared,x)
    u,d=modes[name]
    _,_,up,down=state
    q,s=n.npu_dynamic_quant(x)
    if name=='both':
        raw=torch.ops.lxr_d84.up(q,up,u)
    else:
        raw=torch.ops.lxr_share8.up(q,up,u)
    act,sx=share8._swiglu(shared,raw,s)
    ws=shared.layer.down_proj.weight_scale
    if name=='limited':
        return torch.ops.lxr_share8.down(act,down,ws,sx,d,None)
    return torch.ops.lxr_d84.down(act,down,ws,sx,d)


def compare(y,ref,key,j):
    if not torch.equal(y,ref):
        d=(y.float()-ref.float()).abs()
        raise RuntimeError(('BF16 mismatch',key,j,int((y!=ref).sum()),float(d.max())))


@torch.inference_mode()
def measure(stream,method,moe,layers,count,seed,rank=0,*,paired=False):
    # In this isolated process the benchmark owns every hook and every graph.
    ep=moe.ep_size==8
    t,k=(6,6) if moe.num_experts==384 else (5,3)
    if ep:
        import check_epworker as build
        from runner import ep8910 as hooks
        hooks.install()
    else:
        import check_nzworker as build
        from runner import nz8910 as hooks
    grid=hooks._core_plan['grid']
    side_modes={}
    if paired:
        from micro910 import ep_modes
        assert ep and t==6
        side_modes=ep_modes(grid)
    joins=dict.fromkeys(side_modes,0)
    hooks._overlap=False
    gen=torch.Generator(device='npu').manual_seed(seed*3)
    rng=random.Random(seed)
    # Keep a full-length replay even with a four-bank memory budget. A four-call
    # graph overweights per-replay costs and samples only the first four routers.
    calls=40 if t==6 else 3
    owner=os.environ['MICRO_OWNER']
    tag='target' if t==6 else 'draft'
    if os.getenv('MICRO_ROUTE_SOURCE','builtin')=='bench8':
        data=json.loads(Path(__file__).with_name('replay.json').read_text())
        labels=np.asarray(data[tag][:count],dtype=np.int32)
    else:
        with np.load(Path(__file__).with_name('routes.npz'),allow_pickle=False) as f:
            labels=f[tag+os.environ['MICRO_LENGTH']][:count,:calls]
    if labels.shape!=(count,calls,t*k) or labels.min()<0 or labels.max()>=moe.num_experts:
        raise ValueError('Expected one complete Top-K table per step')
    if ep and owner=='busy':
        from ep_rank import busiest
        labels,_,_=busiest(labels,moe.num_experts,8,dest=rank)
    tags=torch.tensor(labels.astype(np.int32),device='npu').view(count,calls,t,k)
    x=torch.empty(calls,t,5120,device='npu',dtype=torch.bfloat16)
    stride=((t*k+7)//8)*8
    ids=torch.empty(calls,stride,device='npu',dtype=torch.int32)[:,:t*k].view(calls,t,k)
    prob=torch.empty(calls,stride,device='npu')[:,:t*k].view(calls,t,k)
    banks=[]
    packer=DummyPacker()
    for i in range(layers):
        bank=build.model(method,moe,rank if ep else i,seed+i if ep else seed,pack=packer)
        packer.verify=False
        banks.append((bank,*shared_layer(gen)))
        if (i+1)%8==0 or i+1==layers:
            stream.synchronize()
            print('MICRO_WEIGHTS',t,i+1,flush=True)
    if len({p.data_ptr() for layer,_,_ in banks for p in (layer.w13_weight,layer.w2_weight)})!=2*layers:
        raise RuntimeError('Expected independent routed expert weights')
    for i in range(layers,calls):
        banks.append((banks[i%layers][0],*shared_layer(gen)))
    def fresh(j):
        ids.copy_(tags[j%count])
        x.normal_(std=(1.,.125,3.,6.)[j%4],generator=gen)
        prob.uniform_(generator=gen)
        prob.div_(prob.sum(-1,keepdim=True))
    orig=method.apply.__wrapped__
    # As in the production branch, the parent waits immediately before
    # the routed reduction. This slice starts after Top-K, without the gate.
    # Each branch includes its own quantizer for both serial and concurrent runs.
    branch=share8._SharedBranch.__new__(share8._SharedBranch)
    branch.pending=branch.combined=None
    branch.stream=torch.npu.Stream()
    branch.tp=not ep
    branch.modes=(17,5) if grid==24 else (15,7)
    def run(mode):
        merged=(mode in side_modes if paired else mode=='overlap') and torch.npu.is_current_stream_capturing()
        hooks._overlap=merged
        share8._overlap=branch if merged else None
        outputs=[]
        for i,(layer,shared,state) in enumerate(banks):
            z=x[i]
            if merged:
                branch.stream.wait_stream(stream)
                with torch.npu.stream(branch.stream):
                    value=paired_shared(shared,z,state,mode,side_modes) if paired else share8._forward(shared,z,state)
                branch.pending=(layer,shared,z,value,stream)
            args=(layer,z,prob[i],ids[i],None,None)
            if mode in ('cann','cann_shared'):
                y=orig(method,*args).routed_out
            else:
                y=method.apply(*args).routed_out
            if merged:
                if branch.combined is not y:
                    raise RuntimeError('Missing fused join')
                branch.pending=branch.combined=None
                if paired:
                    joins[mode]+=1
            elif paired and mode in side_modes:
                y=y+paired_shared(shared,z,state,mode,side_modes)
            elif mode in ('serial','overlap'):
                y=share8._forward(shared,z,state,routed=y)
            elif mode=='cann_shared':
                y=y+native_shared(shared,z)
            outputs.append(y)
        share8._overlap=None
        hooks._overlap=False
        return outputs
    modes=['cann_shared',*side_modes] if paired else ['cann','routed','cann_shared','serial','overlap']
    graphs={}
    fresh(0)
    for mode in modes:
        run(mode)
        stream.synchronize()
        g=torch.npu.NPUGraph()
        with torch.npu.graph(g,stream=stream):
            result=run(mode)
        graphs[mode]=(g,result)
    coverage=hooks.coverage()['target' if t==6 else 'draft'] if ep else hooks.coverage(moe.num_experts)
    if coverage['validated']!=layers or coverage['captured']!=layers:
        raise RuntimeError(('Missing expert coverage',coverage))
    times={m:[] for m in modes}
    for j in range(-4,count):
        fresh(j)
        rng.shuffle(modes)
        intervals={}
        for mode in modes:
            a,b=torch.npu.Event(enable_timing=True),torch.npu.Event(enable_timing=True)
            a.record()
            graphs[mode][0].replay()
            b.record()
            intervals[mode]=(a,b)
        stream.synchronize()
        if j<0:
            continue
        for mode,(a,b) in intervals.items():
            times[mode].append(a.elapsed_time(b)*1000/calls)
        actual={m:torch.stack(graphs[m][1]).cpu() for m in modes}
        if paired:
            ref=actual['cann_shared']
            if not torch.isfinite(ref).all():
                raise RuntimeError('Nonfinite CANN reference')
            for m in side_modes:
                if not torch.equal(actual[m].view(torch.uint8),ref.view(torch.uint8)):
                    raise RuntimeError(('EP8 pair byte difference',m,j))
            continue
        if not all(torch.isfinite(actual[m]).all() for m in ('cann','cann_shared')):
            raise RuntimeError('Nonfinite CANN results')
        compare(actual['routed'],actual['cann'],'routed',j)
        for m in ('serial','overlap'):
            compare(actual[m],actual['cann_shared'],m,j)
    print(json.dumps(dict(tokens=t,layers=layers,calls=calls,seed=seed,samples=count,coverage=coverage,
                          **(dict(joins=joins,side_modes=side_modes) if paired else {}),
                          grid=grid,packing_checked_bytes=packer.checked,checked_per_path=t*calls*count*5120,us=times,
                          peak_bytes=int(torch.npu.max_memory_allocated())),allow_nan=False),flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('layout',choices=['ep','tp','eppair'])
    p.add_argument('tokens',type=int,choices=[5,6])
    p.add_argument('layers',type=int,choices=range(1,41))
    p.add_argument('steps',type=int,choices=range(8,129))
    a=p.parse_args()
    if not __debug__ or os.getenv('TASK_QUEUE_ENABLE')!='1' or a.tokens==5 and a.layers>3:
        raise RuntimeError('Use the micro launcher with assertions and queue enabled')
    torch.npu.set_device(0)
    torch.npu.config.allow_internal_format=True
    load_custom()
    torch.ops.load_library(str(ROOT/'qkv/build/share8.so'))
    e=384 if a.tokens==6 else 128
    seed=5492 if a.tokens==6 else 4186
    if a.layout in ('ep','eppair'):
        if a.layout=='eppair':
            assert a.tokens==6
            torch.ops.load_library(str(ROOT/'probes/engine8/shared_down/build/op.so'))
        import check_epworker
        owner=os.environ['MICRO_OWNER']
        rank=1 if owner=='busy' else int(owner)
        check_epworker.main(a.layers,a.steps,seed,rank,e,test=partial(measure,paired=a.layout=='eppair'))
    else:
        import check_nzworker
        os.environ.update(LX_REUSE='1',DSV41_REAL_BENCH='1',LX_TP8_W2_PAD='1',
                          LX_DUAL_MODE='6',LX_TAIL='1',LX_TP_OVERLAP='1',LX_SHARE_ADD='1')
        check_nzworker.main(a.layers,a.steps,seed,e,test=measure)


if __name__=='__main__':
    main()
