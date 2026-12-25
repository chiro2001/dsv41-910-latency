"""P1/P3 handoff. Run full mHC through local Q_B and paged SWA write."""
import os, sys, json, random
from statistics import median
import torch
import torch_npu as n
from mix import H, rand, m, fast, ptr, launch, Path
from moe.fast_moe import _w8
import qkv

@torch.inference_mode()
def buffers(t,stream,layers,seed):
    torch.manual_seed(seed+t)
    gen=torch.Generator(device=stream.device).manual_seed(seed+t)
    inp=(rand(layers,t,H),rand(layers,t,4,H),torch.randn(layers,t,4).sigmoid().npu(),
         (2*torch.randn(layers,t,4).sigmoid()).npu(),torch.randn(layers,t,4,4).softmax(-1).npu())
    weights=[torch.stack(z).npu() for z in zip(*(m.make_dummy_weights('cpu',seed+3*j) for j in range(layers)))]
    wc=torch.randint(-127,128,(layers,19,96,H),dtype=torch.int8)
    b=wc.view(layers,19,96,160,32).transpose(2,3).contiguous().npu()
    ws=(torch.rand(layers,1792)*.0002+.0001).bfloat16().npu()
    nz=[n.npu_format_cast(u.reshape(-1,H)[:1792].T.contiguous().npu(),29) for u in wc]
    def alloc(*shape,dtype=torch.float):
        return torch.empty((layers,*shape),dtype=dtype,device='npu')
    buf=[torch.empty_like(v) for v in (inp[1],inp[0],inp[3],inp[4],inp[2])]
    tmp=alloc(t*(20480+20*32)+20*256)
    q,sx,out=alloc(t,H,dtype=torch.int8),alloc(t),alloc(t,1792,dtype=torch.int32)
    ab=alloc(t,1792,dtype=torch.bfloat16)
    args=[ptr(*(a[j] for a in [*inp,*weights,*buf,tmp,q,sx,b,out,ws,ab])) for j in range(layers)]
    s=stream.npu_stream
    # Hold all tensors passed by pointer alive through the last graph replay.
    keep=(tmp,b,out)
    return inp, weights, ws, nz, buf, q, sx, ab, args, s, keep, gen

@torch.inference_mode()
def test(t,stream,layers,samples,seed):
    inp,weights,ws,nz,buf,q,sx,ab,args,s,keep,gen=buffers(t,stream,layers,seed)
    gq,gk=rand(layers,1280),rand(layers,512)
    rot=torch.randn(t,32).repeat_interleave(2,dim=1).view(t,1,1,64)
    c,sn=rot.cos().npu(),rot.sin().npu()
    ids=torch.tensor([[1,126],[1,127],[0,0],[0,1],[0,2],[0,3]][:t],dtype=torch.int32).npu()
    pages=[alloc(2,128,1,512,dtype=torch.bfloat16) for _ in range(2)]
    for tp in [8,1]:
        qb=[_w8(1280,32768//tp,'npu:0',gen) for _ in range(layers)]
        def run(i):
            dest=[]
            for j in range(layers):
                if i==1:
                    launch(s,t,1,7,args[j])
                    vals=[z[j] for z in buf]
                    x,sc,y=q[j],sx[j],ab[j]
                else:
                    vals=fast.fused_mhc(*(z[j] for z in (*inp,*weights)))
                    x,sc=n.npu_dynamic_quant(vals[1])
                    y=n.npu_quant_matmul(x,nz[j],ws[j],pertoken_scale=sc,output_dtype=torch.bfloat16)
                qr,qi,qs=qkv.run(y,gq[j],gk[j],c,sn,pages[i][j],ids,4)
                query=n.npu_quant_matmul(qi,*qb[j],pertoken_scale=qs,output_dtype=torch.bfloat16)
                dest.append((*vals,x,sc,y,qr,qi,qs,query))
            return dest
        graphs=[]
        for i in [0,1]:
            run(i)
            stream.synchronize()
            g=torch.npu.NPUGraph()
            with torch.npu.graph(g,stream=stream):
                results=run(i)
            graphs.append((g,results))
        def validate(v):
            for a in inp[:2]:a.copy_(rand(*a.shape))
            for p in pages:p.fill_(-29.)
            for g,_ in graphs:g.replay()
            stream.synchronize()
            diffs={}
            for col,(label,ref,got) in enumerate(zip(
                  ['resid','norm','post','comb','pre','q','scale','ab','qr','qi','qs','query','pages'],
                  [*zip(*graphs[0][1]),pages[0]],[*zip(*graphs[1][1]),pages[1]],strict=True)):
                x,y=[(z if torch.is_tensor(z) else torch.stack(z)).cpu() for z in (ref,got)]
                assert torch.isfinite(y).all(),label
                if not torch.equal(x,y):
                    diffs[label]=[int((x!=y).sum()),float((x.float()-y).abs().max())]
                if label=='pages':
                    assert (y[:,:,].view(layers,256,512)!=-29.).any(-1).sum()==layers*t
            print('checks',tp,t,v,diffs,flush=True)
            assert not diffs
        validate(0)
        rng=random.Random(seed+tp)
        times=[[],[]]
        for k in range(samples+6):
            order=[0,1]
            rng.shuffle(order)
            ev={}
            for i in order:
                a,d=torch.npu.Event(enable_timing=True),torch.npu.Event(enable_timing=True)
                a.record()
                for _ in range(3):graphs[i][0].replay()
                d.record()
                ev[i]=(a,d)
            stream.synchronize()
            if k>=6:
                for i,(a,d) in ev.items():times[i].append(round(1000*a.elapsed_time(d)/(layers*3),4))
        validate(1)
        for name,us in zip(['current','fused'],times):
            print(json.dumps(dict(method=name,tp=tp,t=t,layers=layers,seed=seed,p50=median(us),
                              p90=sorted(us)[int(.9*len(us))],us=us)),flush=True)
        del graphs,qb

if __name__=="__main__":
    assert os.environ.get("TASK_QUEUE_ENABLE")=="0"
    torch.npu.set_device(0)
    torch.npu.config.allow_internal_format=True
    torch.ops.load_library(str(Path('../../mhc/exact/build/mhc910_fast.so').resolve()))
    qkv.initialize()
    stream=torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        for t in (6,5):test(t,stream,*map(int,sys.argv[1:]))
