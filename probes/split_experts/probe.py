"""One-rank experiments with contiguous split experts and fixed Top-K labels."""
import argparse
import ctypes as ct
from pathlib import Path
import json
import os
import random
import statistics as st
import sys

import numpy as np
import torch
import torch_npu as n
base=Path(__file__).resolve().parent
sys.path.insert(0,str(base.parent/'w4a8'))
from moe.fast_moe import _w4, load_custom, _gmm
from nzcheck import act, native, padded_down
from runner import nz8910

H=5120
DT=torch.bfloat16
KEYS=((6,6,384,40,'target'),(5,3,128,3,'draft'))


def labels(src,experts,ep,rank,busy):
    assert src.dtype.kind in 'iu' and src.min()>=0 and src.max()<experts and 0<=rank<ep
    x=src.astype(np.int32)
    if not busy:
        return x
    width=experts//ep
    a=np.sort(x,axis=-1)
    first=np.diff(a,axis=-1,prepend=-1)!=0
    groups=a[...,None]//width==np.arange(ep)
    owner=(64*(groups&first[...,None]).sum(axis=-2)+groups.sum(axis=-2)).argmax(axis=-1)
    return ((x+(rank-owner[...,None])*width)%experts).astype(np.int32)


def call(lib,name,ptrs,ints,extra=0):
    f=getattr(lib,name)
    f.argtypes=[ct.c_void_p]*(ptrs+1)+[ct.c_uint32]*ints+[ct.c_void_p]*extra
    f.restype=None
    return f


def bind(ep,grid):
    if ep==1:
        d=Path(nz8910.__file__).resolve().parents[1]/'probes/w4a8'
        torch.ops.load_library(str(d/('nz8_core20_op.so' if grid==20 else 'nz8_resident_op.so')))
        torch.ops.load_library(str(d/'nz5_op.so'))
        return None
    lib=ct.CDLL(str(base/f'libhy_{ep}_{grid}.so'))
    return (call(lib,'ep8_dispatch',6,2),call(lib,'lx_ep8_gemm_launch',5,6),
            call(lib,'ep8_act',6,4),call(lib,'ep8_sum',7,2,1))


class Batch:
    def __init__(self,spec,args,gen,nlayers,layer_offset=0):
        self.t,self.k,self.experts,_,self.name=spec
        t,k=self.t,self.k
        self.ep=ep=args.ep
        self.rank=args.rank
        self.e=e=self.experts//ep
        self.first=e*args.rank
        self.width=w=2304*ep//8
        self.layers=nlayers
        m=t*k
        stride=(m+7)//8*8
        self.x=torch.empty((nlayers,t,H),dtype=DT,device='npu')
        self.ids=torch.empty((nlayers,stride),dtype=torch.int32,device='npu')[:,:m].view(nlayers,t,k)
        self.prob=torch.empty((nlayers,stride),dtype=torch.float32,device='npu')[:,:m].view(nlayers,t,k)
        self.mapping=torch.zeros(self.experts,dtype=torch.float32,device='npu')
        self.mapping[self.first:self.first+e]=1
        self.weights=[]
        for j in range(nlayers):
            up=_w4(e,H,2*w,'npu',gen)
            down=_w4(e,w,H,'npu',gen)
            if ep==1:
                down=padded_down(down)
            assert n.get_npu_format(up[0])==n.get_npu_format(down[0])==29
            self.weights.append((up,down))
            if (j+1)%10==0:
                torch.npu.synchronize()
                print('prepared',self.name,j+1,flush=True)
        if ep>1:
            self.tmp=[torch.empty(shape,dtype=dt,device='npu') for shape,dt in (
                ((m,H),torch.int8),((m,),torch.int32),((m,),torch.int32),((m,),torch.float32),
                ((2*m,2*w),torch.float16),((m,w),torch.int8),((m,),torch.float32),((2*m,H),torch.float16))]
        self.inputs=torch.Generator(device='npu').manual_seed(900000+args.seed+layer_offset)
        self.routes={}
        with np.load(args.routes,allow_pickle=False) as data:
            for length in args.lengths:
                a=labels(data[self.name+str(length)],self.experts,ep,self.rank,not args.fixed)
                self.routes[length]=torch.tensor(a[:,:nlayers].reshape(256,nlayers,t,k),device='npu')

    def fresh(self,i,length):
        self.x.normal_(generator=self.inputs)
        self.prob.uniform_(generator=self.inputs)
        self.prob.div_(self.prob.sum(-1,keepdim=True))
        self.ids.copy_(self.routes[length][i])

    def ref(self,i):
        up,down=self.weights[i]
        x,ids,p=self.x[i],self.ids[i],self.prob[i]
        if self.ep==1:
            return native(up,down,x,ids,p)[0]
        e=self.e
        q,idx,groups,sx=n.npu_moe_init_routing_v2(
            x,ids,active_num=self.t*self.k,expert_num=self.experts,expert_tokens_num_type=1,
            expert_tokens_num_flag=True,active_expert_range=[self.first,self.first+e],quant_mode=1)
        mid,sm=act(up,q,sx,groups)
        out=_gmm(mid,sm,groups,down)
        probs=p*self.mapping[ids]
        return n.npu_moe_token_unpermute(out,idx.abs(),probs=probs.bfloat16())

    def custom(self,i,ops,cfg):
        up,down=self.weights[i]
        x,ids,p=self.x[i],self.ids[i],self.prob[i]
        if self.ep==1:
            mo=torch.ops.lxr_nz8 if self.t==6 else torch.ops.lxr_nz5
            mid,sm=mo.up(x,ids,up[0],up[1].squeeze(1),up[2],1,2 if self.t==6 else 6)
            raw=mo.down(mid,ids,down[0],down[1],3)
            return mo.combine(raw,down[2],sm,ids,p)
        dispatch,gemm,activate,combine=ops
        q,idx,tags,sx,r,mid,sm,raw=self.tmp
        a,b,c,d,split=cfg
        m,e,w=self.t*self.k,self.e,self.width
        stream=torch.npu.current_stream().npu_stream
        y=torch.empty_like(x)
        def pointers(*args):
            return [v.data_ptr() for v in args]
        dispatch(stream,*pointers(x,ids,q,idx,tags,sx),self.first,e)
        gemm(stream,*pointers(q,tags,up[0],up[1],r),m,H,2*w,a,e,c)
        activate(stream,*pointers(r,tags,up[2],sx,mid,sm),2*w,e,m,1)
        gemm(stream,*pointers(mid,tags,down[0],down[1],raw),m,w,H,b,e,d)
        combine(stream,*pointers(raw,down[2],sm,idx,tags,p,y),e,split,None)
        return y

    def checks(self,ops,cfg):
        e=self.e
        m=self.t*self.k
        rng=random.Random(self.first+17)
        take=[m,0,1,m//2,3] if self.ep!=1 else [m]
        for count in take:
            ids=np.arange(m,dtype=np.int32)%min(e,7)+self.first
            ids[rng.sample(range(m),m-count)]=(self.first+e)%self.experts
            self.ids[0].copy_(torch.tensor(ids.reshape(self.t,self.k),device='npu'))
            ref=self.ref(0).cpu()
            y=self.custom(0,ops,cfg).cpu()
            require_equal(ref,y,(self.name,count,cfg))
        print('eager ok',self.name,take,flush=True)


def require_equal(x,y,where):
    if not torch.isfinite(x).all() or not torch.equal(x,y):
        ne=x!=y
        at=tuple(torch.nonzero(ne)[0].tolist()) if ne.any() else None
        raise ValueError((where,int(ne.sum()),float((x.float()-y.float()).abs().max()),at))


def baseline(ep,grid):
    # EP=1 uses fixed compiled resident W1 and K320 W2 from bind(). The
    # config indices only select stream tiles when there are EP groups.
    main=(1,3,0 if grid==20 else 6,4,4)
    draft=(8,1,2,2,5) if grid==20 and ep!=2 else (3,1,6,2,4)
    return main,draft


@torch.inference_mode()
def run(args):
    stream=torch.npu.current_stream()
    gen=torch.Generator(device='npu').manual_seed(args.seed)
    ops=bind(args.ep,args.grid)
    configs=baseline(args.ep,args.grid)
    batches=[]
    for j,spec in enumerate(KEYS):
        if args.part!='both' and args.part!=spec[-1]:
            continue
        b=Batch(spec,args,gen,min(spec[3],args.layers),j)
        b.fresh(0,args.lengths[0])
        b.checks(ops,configs[j])
        batches.append((j,b))

    def fresh(idx,length):
        for _,b in batches:
            b.fresh(idx,length)
    def capture(key):
        def replay():
            return [[b.ref(i) if key is None else b.custom(i,ops,key[j]) for i in range(b.layers)]
                    for j,b in batches]
        replay()
        stream.synchronize()
        g=torch.npu.NPUGraph()
        with torch.npu.graph(g,stream=stream):
            out=replay()
        return g,out,torch.npu.Event(enable_timing=True),torch.npu.Event(enable_timing=True)
    def check(outputs):
        return torch.cat([torch.cat(y).cpu() for y in outputs])
    order=[None,configs]
    if args.compare:
        if not (args.ep in (2,4,8) and args.part=='both'):
            raise ValueError('Use both phases to compare candidate tiles')
        for c in args.compare:
            a,b,u,d,z=map(int,c.split(','))
            if not (0<=a<(8 if args.ep==2 else 10) and 0<=b<8 and u in range(8)
                    and d in range(8) and z in (4,5,8)):
                raise ValueError(c)
            candidate=((a,b,u,d,z),configs[1])
            if candidate in order:
                raise ValueError('Duplicate candidate')
            order.append(candidate)
    if args.screen:
        assert args.ep>1 and args.part!='both'
        j=int(args.part=='draft')
        def variant(phase):
            current=list(configs[j])
            if phase=='up':
                for u in range(8 if args.ep==2 else 10):
                    for mode in (0,2,4,6):
                        yield (u,current[1],mode,current[3],current[4])
            elif phase=='down':
                for d in range(8):
                    for mode in (0,2,4,6):
                        yield (current[0],d,current[2],mode,current[4])
            else:
                for z in (4,5,8):
                    yield (*current[:4],z)
        for alternative in variant(args.screen):
            pair=(configs[0],alternative) if j else (alternative,configs[1])
            if pair not in order:
                order.append(pair)
    fresh(0,args.lengths[0])
    graphs={key:capture(key) for key in order}
    rng=random.Random(args.seed)
    route_ids=rng.sample(range(256),args.count)
    for length in args.lengths:
        times={k:[] for k in order}
        checked=0
        for step in range(-4,args.count):
            idx=route_ids[step%args.count]
            fresh(idx,length)
            rng.shuffle(order)
            for key in order:
                g,_,a,b=graphs[key]
                a.record()
                g.replay()
                b.record()
            stream.synchronize()
            if step<0:
                continue
            ref=check(graphs[None][1])
            for key,(_,out,a,b) in graphs.items():
                times[key].append(round(a.elapsed_time(b),6))
                if key is not None:
                    require_equal(ref,check(out),(key,length,idx))
            checked+=ref.numel()
        for key,ms in times.items():
            print(json.dumps(dict(ep=args.ep,grid=args.grid,rank=args.rank,seed=args.seed,part=args.part,
                layers=[b.layers for _,b in batches],length=length,fixed=args.fixed,config=key,checked=checked,
                peak_gib=round(torch.npu.max_memory_allocated()/2**30,5),mean=st.mean(ms),median=st.median(ms),
                indices=route_ids,ms=ms)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ep',type=int,choices=(1,2,4,8),required=True)
    p.add_argument('--grid',type=int,choices=(20,24),default=24)
    p.add_argument('--rank',type=int,default=0)
    p.add_argument('--fixed',action='store_true')
    p.add_argument('--compare',nargs='+')
    p.add_argument('--screen',choices=('up','down','sum'))
    p.add_argument('--count',type=int,default=64)
    p.add_argument('--seed',type=int,default=6147)
    p.add_argument('--part',choices=('target','draft','both'),default='both')
    p.add_argument('--lengths',type=int,choices=(128,2048),nargs='+',default=[128,2048])
    p.add_argument('--layers',type=int,default=40)
    p.add_argument('--routes',type=Path,default=base.parent/'w4a8/routes.npz')
    args=p.parse_args()
    if not __debug__ or os.getenv('TASK_QUEUE_ENABLE')!='0' or not (1<=args.count<=256 and
            1<=args.layers<=40 and 0<=args.rank<args.ep):
        raise ValueError('Use assertions, TASK_QUEUE_ENABLE=0 and valid rank, layer and sample counts')
    if args.compare and args.screen:
        raise ValueError('Select a sweep or a comparison')
    torch.npu.set_device(0)
    torch.npu.config.allow_internal_format=True
    load_custom()
    with torch.npu.stream(torch.npu.Stream()):
        run(args)
