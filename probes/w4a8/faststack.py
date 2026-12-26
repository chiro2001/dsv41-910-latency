"""TP8 local compute validation. --live links layers via partial sums and real gates.
Optional --pair uses two real ranks with TP8 shard sizes. Does not time spec acceptance or token emission."""
import torch,torch_npu as n
import os,json,argparse,random,statistics as st
from pathlib import Path
import numpy as np
from types import SimpleNamespace
from chain import buffers,fast,launch,qkv,m
from mix import ptr
from moe.fast_moe import FastMoE,_w8,_w4,load_custom
from attention import AttentionPlan,Attention910,DraftContext
from attention.attention910 import PAGE
from wo8 import Projection
from gate8 import BoundGate
from bench import custom
import tprun
import ctypes as c
import torch.distributed as dist

def variant(mode):
    return mode.removeprefix('cache_').split('@')[0]

class Layers:
    def __init__(self,plan,t,stream,cfg,trace):
        self.t=t
        self.plan=plan
        self.main=t==6
        count=40 if self.main else 3
        self.count=count
        seed=cfg.seed+(0 if self.main else 60)
        self.cfg=cfg
        self.stream=stream
        self.layers=[Attention910(plan,i+(0 if self.main else 40)) for i in range(count)]
        if not self.main:self.context=DraftContext(self.layers)
        self.data=buffers(t,stream,count,seed)
        gen=self.data[-1]
        if plan.rank:gen.manual_seed(seed+t+plan.rank*100000)
        self.ffn=[m.make_dummy_weights(plan.device,seed+123+j) for j in range(count)]
        self.pos=torch.arange(126,126+t,dtype=torch.int32,device='npu')
        self.xy=torch.tensor([[(126+j)//PAGE,(126+j)%PAGE] for j in range(t)],dtype=torch.int32,device='npu')
        e=384 if self.main else 128
        self.gate=[SimpleNamespace(gate=(torch.randn(5120,e)/5120**.5).bfloat16().T.contiguous().npu().T,
                    bias=(torch.randn(e)*.03).npu(),k=6 if self.main else 3,e=e) for j in range(count)]
        self.shared=[]
        self.routed=[]
        for j in range(4 if self.main else 3):
            up=_w8(5120,576,plan.device,gen)
            self.shared.append(SimpleNamespace(fused_shared=True,s13=up,s13_fp=up[1].float(),s2=_w8(288,5120,plan.device,gen)))
            self.routed.append(getattr(cfg,'routed_weights',tprun.weights)(e,gen) if cfg.tp else
                               (_w4(e//4,5120,4608,plan.device,gen),_w4(e//4,2304,5120,plan.device,gen)))
        tag='target128' if self.main else 'draft128'
        pad=(36 if self.main else 15) if cfg.tp else (16 if self.main else 12)
        self.tile=((320,640) if self.main else (128,512)) if cfg.tp else (128,256)
        self.trace={}
        for k in (['tp'] if cfg.tp else ['r0','r25','r50']):
            raw=np.sort(trace[tag],axis=-1) if cfg.tp else trace[tag+'_'+k]
            assert (raw[:,:,pad:]==255).all()
            self.trace[k]=torch.tensor(raw[:,:,:pad].copy(),dtype=torch.int32).unsqueeze(2).npu()
        self.ids=next(iter(self.trace.values()))[0].clone()
        self.idx=torch.arange(pad,dtype=torch.int32,device='npu')
        qi,sc=n.npu_dynamic_quant(torch.randn(count*pad,5120,device='npu',dtype=torch.bfloat16))
        self.qi=qi.view(count,pad,5120)
        self.sc=sc.view(count,pad)
        for a in self.layers:
            a.swa[:126].normal_(0,1)
            if a.src==a.layer_id:a.long[:126//a.ratio].normal_(0,1)
        self.side=torch.npu.Stream()
        self.side.wait_stream(stream)
        self.wo=[Projection(stream,a.oa,t,'c') for a in self.layers]
        self.gs=[BoundGate(stream,w,gate.gate,t) for w,gate in zip(self.ffn,self.gate)]

    def run(self,mode):
        p,t=self.plan,self.t
        tile=self.tile
        if '@' in mode:
            mode,override=mode.split('@')
            assert self.cfg.live and mode in ('direct','tail','interleave','join','early','jpace')
            if self.main:
                tile=tuple(map(int,override.split('x')))
                assert len(tile)==2
        inp,weights,ws,nz,buf,q,sx,ab,args,s,keep,gen=self.data
        if not self.main:self.context(self.ctx,self.pos6-6)
        step=p.prepare(self.pos,draft=not self.main)
        outputs=[]
        live=self.cfg.live
        joined=mode in ('join','early','jpace')
        if joined:
            join=c.CDLL(str(Path('libjoin.so').resolve())).join8
            join.argtypes=[c.c_void_p,c.c_int,c.c_int,c.c_int,c.POINTER(c.c_void_p)]
            join.restype=None
        direct=joined or mode in ('direct','tail','interleave')
        split=mode in ('interleave','jpace')
        merged=joined or mode in ('tail','interleave')
        assert not direct or live
        for j,a in enumerate(self.layers):
            if not j or not live:state=tuple(v[j] for v in inp)
            if live:
                tmp,b,out=keep
                cur=ptr(*state,*(v[j] for v in [*weights,*buf,tmp,q,sx,b,out,ws,ab]))
            else:cur=args[j]
            if joined and j>0:
                cur=ptr(*state,*(v[j] for v in [*weights,*buf,tmp,q,sx,b,out,ws,ab]),routed,idx,scores,shared)
                join(s,t,1,8 if mode!='join' else 7,cur)
            else:
                launch(s,t,1,7,cur)
            r,y,post,comb,pre=[v[j] for v in buf]
            rope=step.rope[bool(a.ratio)]
            _,qi,qs=qkv.run(ab[j],a.q_gamma,a.kv_gamma,*rope[:2],a.swa.view(-1,PAGE,1,512),self.xy,4)
            query=p.rotary(p.qmm((qi,qs),a.qb).view(t,p.heads,512),rope)
            if a.src==a.layer_id:a.publish(y,step)
            hidden=a.attend(query,step)
            if mode=='base':
                att=a.output(hidden,step)
            else:
                rotated=p.rotary(hidden,rope,inverse=True)
                att=self.wo[j](rotated) @ a.ob
            if self.cfg.pair:dist.all_reduce(att)
            gate=self.gate[j]
            if mode in ('base','wo'):
                r2,x,post2,comb2,pre2=fast.fused_mhc(att,r,pre,post,comb,*self.ffn[j])
                logits=torch.mm(x,gate.gate,out_dtype=torch.float32)
            else:
                r2,x,post2,comb2,pre2,logits=self.gs[j](att,r,pre,post,comb)
            scores,labels,_=n.npu_moe_gating_top_k(logits,k=gate.k,bias=gate.bias,group_select_mode=1,
                        renorm=0,norm_type=2,out_flag=False,routed_scaling_factor=1.5)
            u=j%len(self.shared)
            self.side.wait_stream(self.stream)
            with torch.npu.stream(self.side):
                sq,ss=n.npu_dynamic_quant(x)
                sh=self.shared[u]
                if split:
                    su=n.npu_quant_matmul(sq,*sh.s13,output_dtype=torch.int32)
                else:shared=FastMoE.shared(sh,sq,ss)
            if direct:
                bits,idx,tags,xs=torch.ops.lx_a3_moe.dispatch(x,labels,0,gate.e,True)
                wa,wb=self.routed[u]
                mm=torch.ops.lx_a3_stream.gemm
                op=torch.ops.lx_a3_sparse.merge
                if split:self.side.wait_stream(self.stream)
                raw=mm(bits,tags,*wa[:2],tile[0],2)
                if split:
                    with torch.npu.stream(self.side):
                        smid,sc=torch.ops._C_ascend.npu_dequant_swiglu_quant(
                            x=su,weight_scale=sh.s13_fp,activation_scale=ss,
                            activate_left=True,quant_mode=1,swiglu_mode=1,clamp_limit=10.)
                bits,sm=op(raw,tags,wa[2],xs.view(-1),True)
                if split:
                    with torch.npu.stream(self.side):
                        shared=n.npu_quant_matmul(smid,*sh.s2,pertoken_scale=sc,output_dtype=torch.bfloat16)
                raw=mm(bits,tags,*wb[:2],tile[1],4)
                routed=op(raw,tags,wb[2],sm,False)[0]
            else:
                if live:
                    v,idx,_,xs=n.npu_moe_init_routing_v2(x,labels,active_num=labels.numel(),expert_num=gate.e,
                        expert_tokens_num_type=1,expert_tokens_num_flag=True,active_expert_range=[0,gate.e],quant_mode=1)
                    params=(v,xs.view(-1),labels.view(1,-1),idx,None)
                else:
                    params=self.qi[j],self.sc[j],self.ids[j],self.idx,None
                routed=custom(*self.routed[u],params,*self.tile)
            if live and not merged:
                collapsed=n.npu_moe_token_unpermute(routed,idx.abs(),probs=scores.bfloat16())
            self.stream.wait_stream(self.side)
            if live:
                if joined and j+1<self.count:
                    result=x  # next boundary reads the four pre-combine tensors, x is not read.
                else:
                    result=torch.ops.lx_a3_moe.combine(routed,idx,scores,shared) if merged else collapsed+shared
                if self.cfg.pair:dist.all_reduce(result)
                state=(result,r2,pre2,post2,comb2)
            outputs.append((att,r2,x,post2,comb2,pre2,logits,scores,labels,shared,routed,state[0]))
        return outputs

@torch.inference_mode()
def main(cfg):
    assert os.environ.get('TASK_QUEUE_ENABLE')=='0'
    assert not cfg.live or cfg.tp
    assert cfg.modes[0]=='base' and len(set(cfg.modes))==len(cfg.modes)
    rank=int(os.environ['LOCAL_RANK']) if cfg.pair else 0
    torch.npu.set_device(rank)
    if cfg.pair:
        assert cfg.live and cfg.tp and all(variant(k) in ('base','wo','both','direct','tail','interleave') for k in cfg.modes)
        dist.init_process_group('hccl')
        assert dist.get_world_size()==2
        value=torch.tensor([rank+1.],device='npu')
        dist.all_reduce(value)
        assert value.item()==3
        print('pair ready',rank,flush=True)
    torch.npu.config.allow_internal_format=True
    torch.manual_seed(cfg.seed)
    load_custom()
    torch.ops.load_library(str(Path('../../mhc/exact/build/mhc910_fast.so').resolve()))
    if cfg.live:
        from moe.a3_adapter import load_kernels
        load_kernels()
    if cfg.tp:tprun.load(rank)
    else:
        for so in ['a3build/liblx_a3_candidate.so','a3streambuild/liblx_a3_stream.so']:
            torch.ops.load_library(str(Path('build',so).resolve()))
    qkv.initialize()
    stream=torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        plan=AttentionPlan(f"npu:{rank}",rank=rank,tp=8,max_len=512,nz='kn',wo_a='tbmm',wo_b='nd')
        trace=np.load('routes.npz' if cfg.tp else 'plan.npz')
        stages=[Layers(plan,t,stream,cfg,trace) for t in (6,5)]
        target,draft=stages
        draft.ctx=torch.randn(6,5120,device='npu',dtype=torch.bfloat16)
        draft.pos6=target.pos
        if any(mode.startswith('cache_') for mode in cfg.modes):
            plan._precompute_metadata()
        cache=plan.metadata_cache
        def run(mode):
            plan.metadata_cache=cache if mode.startswith('cache_') else None
            name=mode.removeprefix('cache_')
            return target.run(name)+draft.run(name)
        modes=cfg.modes
        graphs={}
        for mode in modes:
            print("capture",mode,flush=True)
            run(mode)
            stream.synchronize()
            g=torch.npu.NPUGraph()
            with torch.npu.graph(g,stream=stream):out=run(mode)
            graphs[mode]=(g,out)
            g.replay()
            stream.synchronize()
        policies=list(target.trace)
        order=[(k,r) for r in policies for k in modes]
        times={key:[] for key in order}
        def prepare(i,pol):
            if cfg.live:
                for stage,values in zip(stages,inputs):
                    stage.data[0][0][0].copy_(values[i])
            else:
                for stage in stages:stage.ids.copy_(stage.trace[pol][i])
        inputs=[torch.randn(cfg.samples+4,t,5120,dtype=torch.bfloat16,device='npu') for t in (6,5)]
        first_labels={}
        def validate(i):
            for pol in policies:
                prepare(i,pol)
                graphs[modes[0]][0].replay()
                stream.synchronize()
                ref_cpu=[[a.cpu() for a in v] for v in graphs[modes[0]][1]]
                if cfg.live:
                    labels=[torch.stack([entry[8] for entry in seq]) for seq in [ref_cpu[:40],ref_cpu[40:]]]
                    if i==0:first_labels[pol]=labels
                    for name,now,before in zip(['target','draft'],labels,first_labels[pol]):
                        print('route',name,i,'mean_distinct',round(st.mean(torch.unique(row).numel() for row in now),3),
                              'changed_by_layer',[(now!=before).sum().item(),now.numel()],
                              'layers_changed',int((now!=before).flatten(1).any(1).sum()),flush=True)
                if cfg.pair:
                    for col in (0,11):
                        v=torch.cat([row[col] for row in ref_cpu],0).npu()
                        other=v.clone()
                        dist.broadcast(other,0)
                        assert torch.equal(other.cpu(),v.cpu()),('ranks disagree',i,col)
                    print("two ranks agree",rank,i,flush=True)
                for mode in modes[1:]:
                    graphs[mode][0].replay()
                    stream.synchronize()
                    for j,(ref,out) in enumerate(zip(ref_cpu,graphs[mode][1])):
                        active=None if cfg.tp else int(((target.ids[j] if j<40 else draft.ids[j-40]).cpu()!=255).sum())
                        for col,(a,b) in enumerate(zip(ref,out)):
                            if col==11 and variant(mode) in ('join','early','jpace') and j not in (39,42):continue
                            if col==10:a,b=a[:active],b[:active]
                            a,b=a.cpu(),b.cpu()
                            assert torch.isfinite(b).all() and torch.equal(a,b),(i,pol,mode,j,col,int((a!=b).sum()),float((a.float()-b.float()).abs().max()))
                print('checked',i,pol,flush=True)
        validate(0)
        rng=random.Random(cfg.seed)
        for j in range(-4,cfg.samples):
            rng.shuffle(order)
            ev={}
            for key in order:
                mode,pol=key
                prepare(j,pol)
                a,b=torch.npu.Event(enable_timing=True),torch.npu.Event(enable_timing=True)
                a.record()
                graphs[mode][0].replay()
                b.record()
                ev[key]=a,b
            stream.synchronize()
            if j>=0:
                for key,(a,b) in ev.items():times[key].append(round(a.elapsed_time(b),6))
        validate(cfg.samples-1)
        for (mode,pol),ms in times.items():
            if cfg.pair:
                vec=torch.tensor(ms,dtype=torch.float32,device="npu")
                gathered=[torch.empty_like(vec) for _ in range(2)]
                dist.all_gather(gathered,vec)
                if rank:continue
                pair_ms=[v.cpu().tolist() for v in gathered]
                ms=list(map(max,zip(*pair_ms)))
            print(json.dumps(dict(policy=pol,live=cfg.live,mode=mode,seed=cfg.seed,p50=st.median(ms),avg=st.mean(ms),p95=sorted(ms)[int(.95*len(ms))],ms=ms,**({'pair_ms':pair_ms} if cfg.pair else {}))),flush=True)
        if cfg.pair:dist.destroy_process_group()

        if cfg.profile:
            import torch_npu.profiler as prof
            profile_mode=modes[-1]
            for _ in range(5):graphs[profile_mode][0].replay()
            stream.synchronize()
            with prof.profile(activities=[prof.ProfilerActivity.NPU],
                              on_trace_ready=prof.tensorboard_trace_handler(cfg.profile),
                              experimental_config=prof._ExperimentalConfig(profiler_level=prof.ProfilerLevel.Level0)):
                for j in range(7):
                    prepare(j,policies[0])
                    graphs[profile_mode][0].replay()
                stream.synchronize()

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--tp',action='store_true')
    p.add_argument('--live',action='store_true')
    p.add_argument('--samples',type=int,default=96)
    p.add_argument('--seed',type=int,default=2479)
    p.add_argument('--modes',nargs='+',default=['base','wo','both'])
    p.add_argument('--profile')
    p.add_argument('--pair',action='store_true')
    main(p.parse_args())
