"""Pure TP8 local shard, padded 288 -> 320, compare candidate shapes."""
from pathlib import Path
import inspect, json, sys, random, statistics as st
import torch,torch_npu as n
import numpy as np
from bench import custom,native,load_custom
import moe.fast_moe as fm

src=inspect.getsource(fm._w4)
assert '        b[sl]' in src
src=src.replace('        b[sl]', '''        if k==320:
            w[:,288:,:].zero_()
        else:
            w[:,:,288:320].zero_()
            w[:,:,608:640].zero_()
        b[sl]''')
exec(src)

def load(rank=0):
    torch.npu.set_device(rank)
    torch.npu.config.allow_internal_format=True
    import ctypes as c
    assert c.CDLL("libascendcl.so").aclrtSetOpExecuteTimeOut(8)==0
    load_custom()
    for so in ["a3build/liblx_a3_candidate.so","a3streambuild/liblx_a3_stream.so"]:
        torch.ops.load_library(str(Path("tpbuild",so).resolve()))

def weights(e,gen):
    return _w4(e,5120,640,gen.device,gen),_w4(e,320,5120,gen.device,gen)

def step(w1,w2,args,mode):
    q,sx,ids,idx,_=args
    op=torch.ops.lx_a3_sparse
    mm=torch.ops.lx_a3_stream.gemm
    a,b,sa,sb=mode
    bits,tags=op.pack(q,ids,idx)
    raw=mm(bits,tags,w1[0],w1[1],a,sa)
    mid,sm=op.merge(raw,tags,w1[2],sx,True)
    raw=mm(mid,tags,w2[0],w2[1],b,sb)
    return op.merge(raw,tags,w2[2],sm,False)[0]

@torch.inference_mode()
def screen(stream,seed,samples,check):
    gen=torch.Generator(device='npu:0').manual_seed(seed)
    torch.manual_seed(seed)
    for tag,e,t in [('target',384,6),('draft',128,5)]:
        raw=np.load('routes.npz')[tag+'128']
        spans=1 if t==6 else 8
        r=raw.shape[-1]
        layers=raw.shape[1]*spans
        ids=torch.tensor(np.sort(raw.astype(np.int32),axis=-1)).reshape(-1,layers,1,r)
        idsN=ids.npu()
        buf=idsN[0].clone()
        W=[weights(e,gen) for j in range(3)]
        q,sx=n.npu_dynamic_quant(torch.randn(r*layers,5120,dtype=torch.bfloat16,device='npu'))
        q=q.view(layers,r,5120)
        sx=sx.view(layers,r)
        idx=torch.arange(r,dtype=torch.int32,device='npu')
        modes=[(128,640,2,4),(64,640,2,4),(320,640,2,4),(640,640,2,4),(128,1024,2,4),(128,512,2,4),(128,320,2,4),(128,256,2,4),(320,1024,0,0),(128,1024,0,0),(320,640,4,0),(640,1024,0,0)]
        def run(mode):
            return [step(*W[j%3],(q[j],sx[j],buf[j],idx,None),mode) for j in range(layers)]
        def valid(j,i,out):
            labels=ids[i,j].flatten()
            g=torch.bincount(labels.long(),minlength=e).npu()
            ref=native(*W[j%3],(q[j].clone(),sx[j].clone(),buf[j],idx,g),check).cpu()
            assert torch.isfinite(ref).all()
            for key,vals in out.items():
                got=vals[j].cpu()
                assert torch.equal(ref,got),(key,j,int((ref!=got).sum()),(ref-got).abs().max())
        stream.synchronize()
        print('testing',tag,flush=True)
        y=run(modes[0])
        stream.synchronize()
        print("initial candidate completed",flush=True)
        if check!='none':valid(0,0,{'first':y})
        gs,outs={},{}
        for mode in modes:
            print("capture",mode,flush=True)
            run(mode)
            stream.synchronize()
            g=torch.npu.NPUGraph()
            with torch.npu.graph(g,stream=stream):outs[mode]=run(mode)
            gs[mode]=g
        print("replay",tag,flush=True)
        rng=random.Random(seed)
        times={k:[] for k in modes}
        for i in range(-5,min(samples,len(ids))):
            buf.copy_(idsN[i])
            rng.shuffle(modes)
            ev={}
            for k in modes:
                a,b=torch.npu.Event(enable_timing=True),torch.npu.Event(enable_timing=True)
                a.record()
                gs[k].replay()
                b.record()
                ev[k]=a,b
            stream.synchronize()
            if i>=0:
                for k,(a,b) in ev.items():times[k].append(round(a.elapsed_time(b)/spans,6))
            if i in (0,1,min(samples,len(ids))-1):
                for j in [0,1,layers-1]:
                    if check!='none':valid(j,i,outs)
                    else:assert all(torch.equal(outs[modes[0]][j],o[j]) for o in outs.values())
        for mode,ms in times.items():
            print(json.dumps(dict(tag=tag,mode=mode,seed=seed,check=check,avg=st.mean(ms),median=st.median(ms),ms=ms)),flush=True)
if __name__=='__main__':
    load()
    stream=torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        screen(stream,int(sys.argv[1]),int(sys.argv[2]),sys.argv[3])
