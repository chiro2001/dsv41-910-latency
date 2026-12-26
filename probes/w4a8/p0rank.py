"""TP8 shard replay with identical inputs and 40+3 independent expert banks.

The optional --pair-ep run reduces only two of the eight TP8/EP8 shards.

With --packed, each physical W4 slot alternates between NZ and offline packed bytes.
36 GiB per layout cannot both fit in 64 GiB alongside the rest of
the graph. Copies run outside events and each chunk has its own warmup.
"""
import ctypes as ct

import argparse,os,time
from pathlib import Path
import torch,torch_npu as n
import torch.distributed as dist
import numpy as np
import faststack as mod
import p0
import ep_rank
import rank_trials
from moe.a3_adapter import load_kernels
from types import SimpleNamespace
from chain import launch,qkv
from mix import ptr
from moe.fast_moe import FastMoE
from attention.attention910 import PAGE


class Banks:
    def __init__(self,stages,stream,s4_width=0,w2_width=0):
        self.stream=stream
        self.which='nz'
        self.host=[]
        self.device=[]
        self.fn=ct.CDLL("libascendcl.so").aclrtMemcpy
        self.fn.argtypes=[ct.c_void_p,ct.c_size_t,ct.c_void_p,ct.c_size_t,ct.c_int]
        self.fn.restype=ct.c_int
        if s4_width:
            from s4mm import pack
            for up,_ in stages[0].routed:
                w=up[0]
                assert w.dtype==torch.int32 and w.is_contiguous() and not w.storage_offset()
                assert w.nbytes==w.untyped_storage().nbytes()
                compact=pack(w,s4_width)
                assert compact.nbytes*10==w.nbytes*9
                stream.synchronize()
                h1=torch.empty(w.nbytes,dtype=torch.uint8,device='cpu')
                h2=torch.empty(compact.nbytes,dtype=torch.uint8,device='cpu')
                self.copy(h1,w,2)
                self.copy(h2,compact,2)
                self.host.append({'nz':h1,'s4':h2})
                self.device.append(w)
                del compact
            assert len(self.host)==40
            print('S4 staged',s4_width,len(self.host),sum(t.numel() for h in self.host for t in h.values()),flush=True)
            if w2_width:
                # Sharing host objects between layouts also avoids copying
                # unchanged banks on transitions from s4 to s4d and back.
                for h in self.host:h['s4d']=h['s4']
                for _,down in stages[0].routed:
                    w=down[0]
                    assert w.is_contiguous() and not w.storage_offset() and w.nbytes==w.untyped_storage().nbytes()
                    compact=p0.pack(w,w2_width)
                    assert compact.nbytes==w.nbytes
                    stream.synchronize()
                    h1=torch.empty(w.nbytes,dtype=torch.uint8,device='cpu')
                    h2=torch.empty_like(h1)
                    self.copy(h1,w,2)
                    self.copy(h2,compact,2)
                    self.host.append({'nz':h1,'s4':h1,'s4d':h2})
                    self.device.append(w)
                    del compact
                print('staged W2',w2_width,len(self.host)-40,sum(h['nz'].numel()*2 for h in self.host[40:]),flush=True)
            return
        for stage in stages:
            for up,down in stage.routed:
                for (w,_,_),tile in ((up,320),(down,1024)):
                    assert w.dtype==torch.int32 and w.is_contiguous() and not w.storage_offset()
                    assert w.nbytes == w.untyped_storage().nbytes()
                    packed=p0.pack(w,tile)
                    assert w.shape==packed.shape and packed.nbytes==w.nbytes
                    stream.synchronize()
                    h1=torch.empty(w.nbytes,dtype=torch.uint8,device='cpu')
                    h2=torch.empty_like(h1)
                    self.copy(h1,w,2)
                    self.copy(h2,packed,2)
                    self.host.append({'nz':h1,'packed':h2})
                    self.device.append(w)
                    del packed
            print('staged',len(self.host),'weights',flush=True)
    def copy(self,out,inp,direction):
        assert out.nbytes==inp.nbytes or (direction==1 and out.nbytes*9==inp.nbytes*10)
        rc=self.fn(out.data_ptr(),out.nbytes,inp.data_ptr(),inp.nbytes,direction)
        if rc:raise RuntimeError(('aclrtMemcpy',rc))
    def switch(self,kind):
        if self.which==kind:return
        self.stream.synchronize()
        start=time.perf_counter()
        for w,h in zip(self.device,self.host):
            if h[self.which] is not h[kind]:self.copy(w,h[kind],1)
        self.which=kind
        print('switch',kind,round(time.perf_counter()-start,2),'seconds',flush=True)

class Packed:
    def __init__(self,stream):
        self.handle=ct.CDLL(str(Path('p0build/a3streambuild/liblx_a3_stream.so').resolve()))
        self.fn=self.handle.lx_p0_gemm_launch
        self.fn.argtypes=[ct.c_void_p]*6+[ct.c_uint32]*6
        self.fn.restype=None
        self.stream=stream.npu_stream
    def __call__(self,q,tags,w,sc,tile,sched):
        m,k=q.shape
        e,kw,n8=w.shape
        n=n8*8
        tile,sched=((9,0) if k==5120 else (2,0))
        assert kw==k and (k,n) in [(5120,640),(320,5120)] and m in (15,36)
        assert tags.numel()==m and tags.dtype==torch.int32 and sc.shape==(e,1,n)
        out=torch.empty((m*2,n),device=q.device,dtype=torch.float16)
        self.fn(self.stream,*(x.data_ptr() for x in [q,tags,w,sc,out]),m,k,n,tile,e,sched)
        return out

class LocalLayers(mod.Layers):
    def run(self,mode):
        assert self.cfg.live
        if self.cfg.pair:
            assert self.cfg.ep == 8 and self.local_nz is not None
        p,t=self.plan,self.t
        tile=self.tile
        if '@' in mode:
            mode,override=mode.split('@')
            assert self.cfg.live and mode in ('direct','tail','interleave','join','early','jpace')
            if self.main:
                tile=tuple(map(int,override.split('x')))
                assert len(tile)==2
        inp,weights,ws,_,buf,q,sx,ab,_,s,keep,_=self.data
        if not self.main:self.context(self.ctx,self.pos6-6)
        step=p.prepare(self.pos,draft=not self.main)
        outputs=[]
        joined=mode in ('join','early','jpace')
        if joined:
            join=ct.CDLL(str(Path('libjoin.so').resolve())).join8
            join.argtypes=[ct.c_void_p,ct.c_int,ct.c_int,ct.c_int,ct.POINTER(ct.c_void_p)]
            join.restype=None
        split=mode in ('interleave','jpace')
        merged=joined or mode in ('tail','interleave')
        for j,a in enumerate(self.layers):
            if not j:state=tuple(v[j] for v in inp)
            tmp,b,out=keep
            cur=ptr(*state,*(v[j] for v in [*weights,*buf,tmp,q,sx,b,out,ws,ab]))
            rope=step.rope[bool(a.ratio)]
            if self.front:
                assert not joined
                qi,qs=self.front(s,t,cur,a.q_gamma,a.kv_gamma,*rope[:2],a.swa,self.xy)
            else:
                if joined and j>0:
                    cur=ptr(*state,*(v[j] for v in [*weights,*buf,tmp,q,sx,b,out,ws,ab]),routed,idx,scores,shared)
                    join(s,t,1,8 if mode!='join' else 7,cur)
                else:
                    fn,policy=self.roll or (launch,7)
                    fn(s,t,1,policy,cur)
                if self.overlap_kv and a.src==a.layer_id:
                    self.side.wait_stream(self.stream)
                    with torch.npu.stream(self.side):
                        if self.publisher:self.publisher(a,buf[1][j],step)
                        else:a.publish(buf[1][j],step)
                _,qi,qs=qkv.run(ab[j],a.q_gamma,a.kv_gamma,*rope[:2],a.swa.view(-1,PAGE,1,512),self.xy,4)
            r,y,post,comb,pre=[v[j] for v in buf]
            if self.qb_fused:
                query=self.qb_fused(qi,qs,self.qb_banks[self.qb_fused.parts][j],rope)
            else:query=p.rotary(p.qmm((qi,qs),a.qb).view(t,p.heads,512),rope)
            if a.src==a.layer_id:
                if self.overlap_kv:self.stream.wait_stream(self.side)
                elif self.publisher:self.publisher(a,y,step)
                else:a.publish(y,step)
            attention=self.short if a.ratio else self.window
            hidden=attention(a,query,step) if attention else a.attend(query,step)
            if attention and attention.mode:
                z=self.wo[j](hidden)
            elif self.inverse:
                z=self.inverse(self.wo[j],hidden,rope)
            else:
                rotated=p.rotary(hidden,rope,inverse=True)
                z=self.wo[j](rotated)
            att=self.wob(z,self.b_banks[j]) if self.wob else z @ a.ob
            if self.cfg.pair:
                dist.all_reduce(att)
            gate=self.gate[j]
            if self.flat:
                if self.dual:ff,bits,xs,sq,ss=self.dual(self.gs[j],att,r,pre,post,comb)
                else:ff,bits,xs=self.flat.gate(self.gs[j],att,r,pre,post,comb)
                r2,x,post2,comb2,pre2,logits=ff
            else:r2,x,post2,comb2,pre2,logits=self.gs[j](att,r,pre,post,comb)
            if self.early_shared:
                self.side.wait_stream(self.stream)
                with torch.npu.stream(self.side):
                    if not self.dual:sq,ss=n.npu_dynamic_quant(x)
                    shared=self.shared_mm(self.shared[j],sq,ss)
            scores,_,_=n.npu_moe_gating_top_k(logits,k=gate.k,bias=gate.bias,group_select_mode=1,
                        renorm=0,norm_type=2,out_flag=False,routed_scaling_factor=1.5)
            # Keep the live scores but fix the expert workload across variants.
            labels=self.selection[j]
            if not self.early_shared:
                self.side.wait_stream(self.stream)
                with torch.npu.stream(self.side):
                    sq,ss=n.npu_dynamic_quant(x)
                    sh=self.shared[j]
                    if split:
                        su=n.npu_quant_matmul(sq,*sh.s13,output_dtype=torch.int32)
                    else:shared=self.shared_mm(sh,sq,ss)
            if self.local_nz is not None:
                wa,wb=self.routed[j]
                extra=(bits,xs) if self.flat else ()
                routed=self.local_nz(wa,wb,x,labels,scores,*extra)
                self.stream.wait_stream(self.side)
                if self.main and self.local_nz.end:
                    routed,result=self.local_nz.finish(routed,wb[2],labels,scores,shared)
                else:
                    result=routed+shared
                # The validated output here is after expert weighting.
                idx=tags=labels
            else:
                ops=torch.ops.lx_ep_rank if self.cfg.ep>1 else torch.ops.lx_a3_moe
                if self.flat:
                    idx,tags=self.flat.idx,labels.view(-1)
                else:bits,idx,tags,xs=ops.dispatch(x,labels,0,gate.e//self.cfg.ep,True)
                wa,wb=self.routed[j]
                mm=self.mm
                op=self.merge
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
                if self.wait_down:
                    self.stream.wait_stream(self.side)
                if self.down:
                    assert self.main and not joined and not split
                    routed,result=self.down(bits,tags,wb,sm,idx,labels,scores,shared)
                else:
                    raw=mm(bits,tags,*wb[:2],tile[1],4)
                    routed=raw if self.finish and self.finish.mode else op(raw,tags,wb[2],sm,False)[0]
                    if not merged:
                        collapsed=n.npu_moe_token_unpermute(routed,idx.abs(),probs=scores.bfloat16())
                    if not self.wait_down:self.stream.wait_stream(self.side)
                    if joined and j+1<self.count:
                        result=x  # next boundary reads the four pre-combine tensors, x is not read.
                    else:
                        if self.finish:result=self.finish(routed,wb[2],sm,idx,labels,scores,shared)
                        elif merged:result=torch.ops.lx_a3_moe.combine(routed,idx,scores,shared)
                        else:result=collapsed+shared
            if self.cfg.pair:
                dist.all_reduce(result)
            state=(result,r2,pre2,post2,comb2)
            outputs.append((att,r2,x,post2,comb2,pre2,logits,scores,labels,shared,routed,state[0],idx,tags,qi,qs,a.swa[126:126+t],query))
        return outputs


@torch.inference_mode()
def main(args):
    seed=args.seed
    count=args.count
    rank=int(os.environ['LOCAL_RANK']) if args.pair_ep else 0
    torch.npu.set_device(rank)
    device=f'npu:{rank}'
    if args.pair_ep:
        dist.init_process_group('hccl')
        assert dist.get_world_size()==2 and dist.get_rank()==rank
        check=torch.tensor([rank+1.],device=device)
        dist.all_reduce(check)
        assert check.item()==3.
    torch.npu.config.allow_internal_format=True
    torch.manual_seed(seed)
    mod.load_custom()
    torch.ops.load_library(str(Path('../../mhc/exact/build/mhc910_fast.so').resolve()))
    load_kernels()
    if args.ep == 1:
        mod.tprun.load()
        weights=mod.tprun.weights
        if args.modelslim_nz:
            from nzrank import weights
            torch.ops.load_library(str(Path(os.getenv('NZ8_OP', 'nz8_op.so')).resolve()))
        if not args.convert and any(k.startswith('narrow') for k in args.modes):
            assert not args.packed
            from narrow import weights
            print('mirrored 32 up channels into gate padding',flush=True)
    else:
        assert not args.packed
        weights=ep_rank.setup(args.ep)
        if args.stream_ep is not None:
            torch.ops.load_library(str(Path(os.getenv('EP8_OP', 'ep8_op.so')).resolve()))
        torch.manual_seed(seed)
    mod.qkv.initialize()
    stream=torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        plan=mod.AttentionPlan(device,rank=rank,tp=8,max_len=512,nz='kn',wo_a='tbmm',wo_b='nd')
        trace=np.load('routes.npz')
        cfg=SimpleNamespace(seed=seed,pair=args.pair_ep,tp=True,live=True,ep=args.ep,routed_weights=weights)
        stages=[LocalLayers(plan,t,stream,cfg,trace) for t in (6,5)]
        target,draft=stages
        draft.ctx=torch.randn(6,5120,device='npu',dtype=torch.bfloat16)
        draft.pos6=target.pos
        inputs=[torch.randn(count+4,t,5120,dtype=torch.bfloat16,device='npu') for t in (6,5)]
        for stage,tag in zip(stages,('target128','draft128')):
            ids=trace[tag].astype(np.int32)
            if args.ep>1:
                stage.tile=(128,256)
                ids,distinct,slots=ep_rank.busiest(ids,stage.gate[0].e,args.ep,dest=args.stream_ep)
                print('owner',tag,args.ep,distinct[:count].mean(),slots[:count].mean(),flush=True)
            stage.recorded=torch.tensor(ids).view(256,stage.count,stage.t,-1).npu()
            if (args.modelslim_nz or args.stream_ep is not None) and stage.main:
                stage.selection=torch.empty((40,40),dtype=torch.int32,device='npu')[:,:36].view(40,6,6)
                stage.selection.copy_(stage.recorded[0])
            elif args.stream_ep is not None or (args.modelslim_nz and any(k.startswith(('nz3','nz4','nz5')) for k in args.modes)):
                stage.selection=torch.empty((3,16),dtype=torch.int32,device='npu')[:,:15].view(3,5,3)
                stage.selection.copy_(stage.recorded[0])
            else:
                stage.selection=stage.recorded[0].clone()
        plan._precompute_metadata()
        print('initial GiB',torch.npu.memory_allocated()/2**30,flush=True)
        # Build the remaining 36 independent banks once outside capture.
        gen=target.data[-1]
        for j in range(4,40):
            up=mod._w8(5120,576,device,gen)
            target.shared.append(SimpleNamespace(fused_shared=True,s13=up,s13_fp=up[1].float(),s2=mod._w8(288,5120,device,gen)))
            target.routed.append(weights(384,gen))
            if (j+1)%8==0:
                stream.synchronize()
                print('banks',j+1,'GiB',torch.npu.memory_allocated()/2**30,flush=True)
        for matrix in (0,1):
            assert len({w[matrix][0].data_ptr() for stage in stages for w in stage.routed})==43
        run(args,stages,stream,inputs)
    if args.pair_ep:
        dist.destroy_process_group()

def run(args,stages,stream,inputs):
    if args.s4_width:
        packed=None
        banks=Banks(stages,stream,args.s4_width,args.w2_width)
    elif args.packed:
        packed=Packed(stream)
        banks=Banks(stages,stream)
    else:
        packed=banks=None
    rank_trials.measure(args,stages,stream,inputs,banks,packed)

if __name__=='__main__':
    assert os.environ.get('TASK_QUEUE_ENABLE')=='0'
    ap=argparse.ArgumentParser()
    ap.add_argument('--seed',type=int,default=831)
    ap.add_argument('--count',type=int,default=96)
    ap.add_argument('--chunk',type=int,default=16)
    ap.add_argument('--packed',action='store_true')
    ap.add_argument('--modes',nargs='+',default=['direct','jpace'])
    ap.add_argument('--profile')
    ap.add_argument('--s4-width',type=int,choices=(0,96,144,192,288),default=0)
    ap.add_argument('--w2-width',type=int,choices=(0,320,640),default=0)
    ap.add_argument('--modelslim-nz',action='store_true',help='use 576-column W1 and padded W2 with native or NZ routing')
    ap.add_argument('--convert',action='store_true',help='check original NZ outputs before mirroring W1')
    ap.add_argument('--check-outputs',nargs='+',default=[])
    ap.add_argument('--ep',type=int,choices=(1,4,8),default=1)
    ap.add_argument('--stream-ep',type=int,choices=range(8),help='rotate each busiest owner onto this EP8 rank')
    ap.add_argument('--pair-ep',action='store_true',help='torchrun with a second EP8 owner and two-rank reductions')
    args=ap.parse_args()
    if args.pair_ep:
        assert args.stream_ep is not None and args.stream_ep < 7 and args.ep==8
        assert not args.profile
    if args.stream_ep is not None:
        assert not (args.convert or args.packed or args.s4_width or args.w2_width) and args.ep==8
        assert args.modes[0]=='direct' and all(k.startswith('ep') for k in args.modes[1:])
        assert args.check_outputs
    if args.modelslim_nz:
        assert not (args.convert or args.packed or args.s4_width or args.w2_width) and args.ep==1
        assert args.modes[0]=='direct' and all(k.startswith('nz') for k in args.modes[1:])
        assert args.check_outputs
    if args.w2_width:assert args.s4_width==144
    if args.s4_width or any(k.startswith('s4_') for k in args.modes):
        assert not args.convert and not args.packed and args.ep==1
        assert 'narrow192x2' in args.modes and args.check_outputs
    if args.convert:
        assert args.ep==1 and not args.packed and args.check_outputs
    assert all(k in args.modes for k in args.check_outputs)
    assert args.chunk>0 and args.count%args.chunk==0 and 8<=args.count<=256
    main(args)
