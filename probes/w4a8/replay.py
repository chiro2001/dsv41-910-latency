"""Replay largest local active set per layer, before communication and combine."""
import argparse, json, random, statistics
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
import torch_npu as n
from bench import native, custom, _w4, load_custom
from moe.fast_moe import FastMoE, _w8

def shape(cfg,stream,tag,gen):
    target=tag=='target'
    spans,ls,e,t=(1,40,48,6) if target else (8,3,16,5)
    layers=spans*ls
    pad=(36 if target else 15) if cfg.full else (16 if target else 12)
    total=256//spans
    policies=cfg.policy
    plan=np.load('plan.npz')
    d=1152 if cfg.half else 2304
    W=[]
    for _ in range(cfg.banks):
        W.append((_w4(2*e,5120,2*d,'npu:0',gen),_w4(2*e,d,5120,'npu:0',gen)))
    S={}
    for tp in [8,1]:
        if not any(m.endswith('t'+str(tp)) for m in cfg.methods): continue
        S[tp]=[]
        for _ in range(cfg.banks):
            d=2304//tp
            up=_w8(5120,2*d,'npu:0',gen)
            S[tp].append(SimpleNamespace(fused_shared=True,s13=up,s13_fp=up[1].float(),s2=_w8(d,5120,'npu:0',gen)))
    q,sx=n.npu_dynamic_quant(torch.randn(layers*pad,5120,device='npu',dtype=torch.bfloat16))
    q=q.view(layers,pad,-1)
    sx=sx.view(layers,pad)
    hq,hs=n.npu_dynamic_quant(torch.randn(layers*t,5120,device='npu',dtype=torch.bfloat16))
    hq=hq.view(layers,t,-1)
    hs=hs.view(layers,t)
    idx=torch.arange(pad,dtype=torch.int32,device='npu')
    buf=torch.full((layers,1,pad),255,dtype=torch.int32,device="npu")
    side=torch.npu.Stream()
    side.wait_stream(stream)
    if any(method.startswith('mix_') for method in cfg.methods):
        from inject import Inline
        inline={m:Inline(stream,W,q,sx,buf,idx) for m in cfg.methods if m.startswith("mix_")}
    def run(mode):
        tile,flag=mode.split('_')
        if tile!="mix":a,b=map(int,tile.split(','))
        def shared(j):
            return FastMoE.shared(S[int(flag[-1])][j%cfg.banks],hq[j],hs[j])
        out=[]
        for j in range(layers):
            sh=None
            if flag.startswith('o'):
                side.wait_stream(stream)
                with torch.npu.stream(side):sh=shared(j)
            z=inline[mode](j) if tile=="mix" else custom(*W[j%cfg.banks],(q[j],sx[j],buf[j],idx,None),a,b)
            if flag.startswith('s'):sh=shared(j)
            if flag.startswith('o'):stream.wait_stream(side)
            out.append((z,sh))
        return out
    graphs={}
    for name in cfg.methods:
        print("capture",tag,name,flush=True)
        run(name)
        run(name)
        stream.synchronize()
        g=torch.npu.NPUGraph()
        with torch.npu.graph(g,stream=stream):
            out=run(name)
        graphs[name]=(g,out)
    for prompt in cfg.prompts:
        print("replay",tag,prompt,flush=True)
        ids={}
        for pol in policies:
            raw=plan[f"{tag}{prompt}_{pol}"]
            assert np.all(raw[:,:,pad:]==255)
            ids[pol]=torch.tensor(raw[:,:,:pad].copy(),dtype=torch.int32).view(total,layers,1,pad)
        ids_n={k:v.npu() for k,v in ids.items()}
        rng=random.Random(cfg.seed+prompt)
        order=[(pol,k) for pol in policies for k in cfg.methods]
        times={spec:[] for spec in order}
        checked={spec:0 for spec in order}
        for i in range(-4,min(total,cfg.samples)):
            rng.shuffle(order)
            ev={}
            for pol,k in order:
                buf.copy_(ids_n[pol][i])
                a,b=torch.npu.Event(enable_timing=True),torch.npu.Event(enable_timing=True)
                a.record()
                graphs[k][0].replay()
                b.record()
                ev[(pol,k)]=a,b
            stream.synchronize()
            if i>=0:
                for spec,(a,b) in ev.items():times[spec].append(round(a.elapsed_time(b)/spans,6))
            if i in (0,min(total,cfg.samples)-1):
                for pol in policies:
                    buf.copy_(ids_n[pol][i])
                    for g,_ in graphs.values():g.replay()
                    stream.synchronize()
                    for j in [0,layers//3,layers-1]:
                        labels=ids[pol][i,j,0]
                        valid=labels[labels!=255]
                        assert len(valid) and valid.max()<2*e
                        m=len(valid)
                        groups=torch.bincount(valid.long(),minlength=2*e)
                        assert groups.max()<=t
                        args=q[j,:m].clone(),sx[j,:m].clone(),None,None,groups.npu()
                        ref=native(*W[j%cfg.banks],args,'vllm').cpu()
                        assert torch.isfinite(ref).all()
                        shared_ref={}
                        for k,(_,out) in graphs.items():
                            z,sh=out[j]
                            assert torch.equal(z[:m].cpu(),ref),(k,pol,i,j,valid)
                            checked[(pol,k)]+=ref.numel()
                            if sh is not None:
                                tp=int(k[-1])
                                if tp not in shared_ref:shared_ref[tp]=FastMoE.shared(S[tp][j%cfg.banks],hq[j],hs[j]).cpu()
                                assert torch.equal(sh.cpu(),shared_ref[tp])
        for (pol,k),ts in times.items():
            print(json.dumps(dict(tag=tag,prompt=prompt,policy=pol,method=k,pad=pad,banks=cfg.banks,
                 seed=cfg.seed,spans=spans,checked=checked[pol,k],p50=statistics.median(ts),
                 p90=sorted(ts)[int(.90*len(ts))],mean=statistics.mean(ts),ms=ts)),flush=True)

@torch.inference_mode()
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--banks',type=int,default=6)
    p.add_argument('--samples',type=int,default=256)
    p.add_argument('--seed',type=int,default=3114)
    p.add_argument('--half',action='store_true')
    p.add_argument('--full',action='store_true')
    p.add_argument('--prompts',type=int,nargs='+',default=[128,2048])
    p.add_argument('--policy',nargs='+',default=['r0','r25','r50','ideal'])
    p.add_argument('--methods',nargs='+',default=['256,512_r','128,256_r','128,256_st8','128,256_ot8','128,256_ot1'])
    a=p.parse_args()
    assert all(pol.startswith("pair")==a.half for pol in a.policy)
    if a.half:assert a.full and not any(z.startswith('mix') for z in a.methods)
    torch.npu.set_device(0)
    torch.npu.config.allow_internal_format=True
    torch.npu.manual_seed(a.seed)
    load_custom()
    for so in ('a3build/liblx_a3_candidate.so','a3streambuild/liblx_a3_stream.so'):
        torch.ops.load_library(str(Path('pair_build' if a.half and so.startswith('a3stream') else 'build',so).resolve()))
    s=torch.npu.Stream()
    s.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(s):
        gen=torch.Generator(device='npu:0').manual_seed(a.seed)
        for tag in ['target','draft']:
            shape(a,s,tag,gen)
            s.synchronize()
if __name__=='__main__':main()
