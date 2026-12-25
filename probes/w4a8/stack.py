"""One graph for the compute-only TP/EP proxy. Layers use independent inputs.
No HCCL, no dispatch/combine, no logits. Timings are not decode step times.
"""
import os, sys, random, json
from pathlib import Path
from types import SimpleNamespace
from statistics import median,mean
import torch
import torch_npu as n
import numpy as np
from chain import buffers,fast,m,launch,qkv
from bench import custom,load_custom,_w4
from moe.fast_moe import _w8,FastMoE
from attention import AttentionPlan,Attention910,DraftContext
from attention.attention910 import PAGE

class Stack:
    def __init__(self,plan,t,stream,seed,trace,half):
        self.t=t
        self.plan=plan
        self.main=t==6
        count=40 if self.main else 3
        self.count=count
        self.layers=[Attention910(plan,i+(0 if self.main else 40)) for i in range(count)]
        if not self.main:self.context=DraftContext(self.layers)
        self.data=buffers(t,stream,count,seed)
        gen=self.data[-1]
        self.ffn=[m.make_dummy_weights('npu:0',seed+123+j) for j in range(count)]
        self.pos=torch.arange(126,126+t,dtype=torch.int32,device='npu')
        self.xy=torch.tensor([[(126+j)//PAGE,(126+j)%PAGE] for j in range(t)],dtype=torch.int32,device='npu')
        e=48 if self.main else 16
        self.gate=[SimpleNamespace(gate=(torch.randn(5120,e*8)/5120**.5).bfloat16().T.contiguous().npu().T,
                    bias=(torch.randn(e*8)*.03).npu(),k=6 if self.main else 3) for j in range(count)]
        self.shared=[]
        self.routed=[]
        for j in range(4 if self.main else 3):
            d=2304//plan.tp
            up=_w8(5120,2*d,'npu:0',gen)
            self.shared.append(SimpleNamespace(fused_shared=True,s13=up,s13_fp=up[1].float(),s2=_w8(d,5120,'npu:0',gen)))
            d=1152 if half else 2304
            self.routed.append((_w4(2*e,5120,2*d,'npu:0',gen),_w4(2*e,d,5120,'npu:0',gen)))
        tag='target128_' if self.main else 'draft128_'
        pad=(36 if self.main else 15) if half else (16 if self.main else 12)
        self.tile=(256,512) if half else (128,256)
        self.trace={}
        for k in (['pairfixed','pair'] if half else ['r0','r25','r50']):
            raw=trace[tag+k]
            assert (raw[:,:,pad:]==255).all()
            self.trace[k]=torch.tensor(raw[:,:,:pad].copy(),dtype=torch.int32).unsqueeze(2).npu()
        self.ids=next(iter(self.trace.values()))[0].clone()
        self.idx=torch.arange(pad,dtype=torch.int32,device='npu')
        # Surrogate post-dispatch input separate from the live gate.
        qi,sc=n.npu_dynamic_quant(torch.randn(count*pad,5120,device='npu',dtype=torch.bfloat16))
        self.qi=qi.view(count,pad,5120)
        self.sc=sc.view(count,pad)
        for a in self.layers:
            a.swa[:126].normal_(0,1)
            if a.src==a.layer_id:a.long[:126//a.ratio].normal_(0,1)
    def layouts(self):
        assert self.plan.tp==8
        self.side=torch.npu.Stream()
        self.side.wait_stream(torch.npu.current_stream())
        self.nzout=[(n.npu_format_cast(a.oa[0].t().contiguous(),29).t(),
                     n.npu_format_cast(a.ob.t().contiguous(),29).t()) for a in self.layers]

    def run(self,fused):
        p,t=self.plan,self.t
        inp,weights,ws,nz,buf,q,sx,ab,args,s,_,gen=self.data
        if not self.main:self.context(self.ctx,self.pos6-6)
        step=p.prepare(self.pos,draft=not self.main)
        outputs=[]
        for j,a in enumerate(self.layers):
            if fused not in (0,6,7):
                launch(s,t,1,7,args[j])
                r,y,post,comb,pre=[v[j] for v in buf]
                z=ab[j]
            else:
                r,y,post,comb,pre=fast.fused_mhc(*(v[j] for v in (*inp,*weights)))
                z=p.qmm(p.quant(y),(nz[j],ws[j]))
            rope=step.rope[bool(a.ratio)]
            _,qi,qs=qkv.run(z,a.q_gamma,a.kv_gamma,*rope[:2],a.swa.view(-1,PAGE,1,512),self.xy,4)
            query=p.rotary(p.qmm((qi,qs),a.qb).view(t,p.heads,512),rope)
            if a.src==a.layer_id:a.publish(y,step)
            hidden=a.attend(query,step)
            if fused in (2,3):
                wa,wb=self.nzout[j] if fused==3 else (a.oa[0],a.ob)
                zrot=p.rotary(hidden,rope,inverse=True).view(t,4096)
                att=(zrot @ wa) @ wb
            else:
                att=a.output(hidden,step)
            # Wo_B is the local partial. The missing remote ranks are never fabricated.
            r2,x,post2,comb2,pre2=fast.fused_mhc(att,r,pre,post,comb,*self.ffn[j])
            if fused not in (5,7):scores,labels=FastMoE.route(self.gate[j],x)
            u=j%len(self.shared)
            if fused in (4,5,6,7):
                stream=torch.npu.current_stream()
                self.side.wait_stream(stream)
                with torch.npu.stream(self.side):
                    shared=FastMoE.shared(self.shared[u],*n.npu_dynamic_quant(x))
            else:
                shared=FastMoE.shared(self.shared[u],*n.npu_dynamic_quant(x))
            if fused in (5,7):scores,labels=FastMoE.route(self.gate[j],x)
            routed=custom(*self.routed[u],(self.qi[j],self.sc[j],self.ids[j],self.idx,None),*self.tile)
            if fused in (4,5,6,7):stream.wait_stream(self.side)
            outputs.append((att,r2,x,post2,comb2,pre2,scores,labels,shared,routed))
        return outputs

@torch.inference_mode()
def main(tp,half,samples,seed,layouts=0):
    assert os.environ.get('TASK_QUEUE_ENABLE')=='0'
    torch.npu.set_device(0)
    torch.npu.config.allow_internal_format=True
    torch.manual_seed(seed)
    load_custom()
    for so in ['../../mhc/exact/build/mhc910_fast.so','build/a3build/liblx_a3_candidate.so',
               ('pair_build' if half else 'build')+'/a3streambuild/liblx_a3_stream.so']:
        torch.ops.load_library(str(Path(so).resolve()))
    qkv.initialize()
    stream=torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        plan=AttentionPlan('npu:0',tp=tp,max_len=512,nz='kn',wo_a='tbmm',wo_b='nd')
        trace=np.load('plan.npz')
        main=Stack(plan,6,stream,seed,trace,half)
        draft=Stack(plan,5,stream,seed+60,trace,half)
        draft.ctx=torch.randn(6,5120,device='npu',dtype=torch.bfloat16)
        draft.pos6=main.pos
        def run(f):return main.run(f)+draft.run(f)
        modes=[0,1,4,5,6,7] if layouts==2 else list(range(6 if layouts else 2))
        if layouts:
            main.layouts()
            draft.layouts()
        graphs={}
        for i in modes:
            print("warmup",i,flush=True)
            run(i)
            stream.synchronize()
            g=torch.npu.NPUGraph()
            with torch.npu.graph(g,stream=stream):out=run(i)
            graphs[i]=(g,out)
            g.replay()
            stream.synchronize()
        first=next(iter(main.trace))
        def update(j,pol):
            main.ids.copy_(main.trace[pol][j])
            draft.ids.copy_(draft.trace[pol][j])
        def validate(j):
            update(j,first)
            for g,_ in graphs.values():g.replay()
            stream.synchronize()
            for variant in modes[1:]:
                for k,(r,z) in enumerate(zip(graphs[0][1],graphs[variant][1])):
                    ids=main.ids[k] if k<40 else draft.ids[k-40]
                    size=int((ids.cpu()!=255).sum())
                    for col,(a,b) in enumerate(zip(r,z)):
                        if col==9:a,b=a[:size],b[:size]
                        a,b=a.cpu(),b.cpu()
                        assert torch.isfinite(b).all()
                        if not torch.equal(a,b):
                            if variant==1:raise AssertionError((k,col,int((a!=b).sum())))
                            invalid.add(variant)
                            print("mismatch",variant,j,k,col,int((a!=b).sum()),flush=True)
                            break
                    if variant in invalid:break
            print("validated",j,flush=True)
        invalid=set()
        validate(0)
        rng=random.Random(seed)
        order=[(0,first)]+[(i,k) for k in main.trace for i in modes[1:] if i not in invalid and (layouts!=2 or i not in [5,6,7] or k==first)]
        times={key:[] for key in order}
        for j in range(-4,samples):
            rng.shuffle(order)
            ev={}
            for key in order:
                f,pol=key
                update(j,pol)
                a,b=torch.npu.Event(enable_timing=True),torch.npu.Event(enable_timing=True)
                a.record()
                graphs[f][0].replay()
                b.record()
                ev[key]=a,b
            stream.synchronize()
            if j>=0:
                for key,(a,b) in ev.items():times[key].append(round(a.elapsed_time(b),6))
        validate(samples-1)
        for (f,pol),ms in times.items():
            if f in invalid:continue
            print(json.dumps(dict(tp=tp,policy=pol,fused=f,seed=seed,p50=median(ms),mean=mean(ms),
                  p95=sorted(ms)[int(.95*len(ms))],ms=ms)),flush=True)

if __name__=='__main__':main(*map(int,sys.argv[1:]))
