"""BS1, five draft steps. Compare samples and all written cache elements."""
import os,json,random,statistics,importlib
import torch,torch_npu
import bias910,scan910

@torch.inference_mode()
def check(stream):
    mod=importlib.import_module('vllm_ascend.ops.triton.sample.categorical_sample')
    saved=mod._categorical_sample_kernel
    os.environ['LX_SCAN']='draft'
    scan910.install()
    run=bias910.compile_sampler()
    fast=mod._categorical_sample_kernel
    seed=170101
    rng=random.Random(seed)
    g=torch.Generator(device='npu').manual_seed(seed)
    vocab=129280
    repeats=int(os.getenv('B_REP','32'))
    counts=int(os.getenv('B_COUNT','96'))
    for dt,pi,cty,ithe,rows,pad in [
        (torch.bfloat16,torch.int64,torch.bfloat16,torch.int64,1,0),
        (torch.bfloat16,torch.int64,torch.float32,torch.int64,1,0),
        (torch.bfloat16,torch.int64,torch.float32,torch.int32,4,32),
        (torch.float32,torch.int64,torch.float32,torch.int32,4,32),
        (torch.bfloat16,torch.int32,torch.float32,torch.int32,4,32)]:
        def new(shape,d=dt):
            return torch.empty(shape,device='npu',dtype=d)
        x=new((5,vocab))
        b=new(x.shape)
        idx=new((1,),ithe)
        pos=new((5,1),pi)
        temp=new((4,),torch.float32)
        seeds=new((4,),torch.int64)
        cols=torch.arange(5,device='npu',dtype=torch.int32)
        caches=[new((rows,5,vocab+pad),cty) for _ in range(3)]
        def change(i):
            idx.fill_(([-1,0,1,3][i%4] if i<12 else i%4) if rows==4 else (-1 if i==8 else 0))
            pos.copy_(torch.arange(5,device='npu',dtype=pi).view(5,1)+i*11+124)
            temp.fill_(([0.,.1,1.,1.25,2.,.65,1.,1.][i%8] if i<12 else 1.))
            seeds.random_(1,2147483647,generator=g)
            x.normal_(0.,1.5,generator=g);b.normal_(0.,.7,generator=g)
            if i==1:x.fill_(1.);b.fill_(-1.)
            if i==2: x.fill_(-1000);b.zero_();x[:,-1]=200
            if i==3: x[:,::2]=float('-inf')
            if i==4: x.fill_(1.);b.fill_(.00390625)
            if i==5: x.fill_(-500);b.normal_(0.,100,generator=g)
            for c in caches:c.fill_(17.)
        def call(m):
            mod._categorical_sample_kernel=saved if m==0 else fast
            ret=[]
            for step in range(5):
                logits=x[step:step+1];bias=b[step:step+1]
                if m==2:
                    z=run(logits,bias,idx,temp,seeds,pos[step],caches[m],cols[step])
                else:
                    z=mod.categorical_sample(logits,idx,temp,seeds,pos[step]-1,True,True,
                        logits_cache=caches[m],logits_cache_col=cols[step],bias=bias)
                ret.append(z)
            return ret
        def compare(ref,a,b,tag):
            ref,a,b=[torch.cat(t).cpu() for t in (ref,a,b)]
            assert torch.equal(ref,a) and torch.equal(ref,b),(tag,ref,a,b)
            c0,c1,c2=[c.cpu() for c in caches]
            if not torch.equal(c0,c1) or not torch.equal(c1,c2):
                d=(c0!=c1)|(c0!=c2)
                ix=tuple(d.nonzero()[0].tolist())
                raise AssertionError((tag,int(d.sum()),ix,float(c0[ix]),float(c1[ix]),float(c2[ix])))
        print('BIAS step',dt,pi,flush=True)
        for i in range(12):
            change(i)
            compare(*[call(m) for m in range(3)],('eager',i))
        change(77)
        graphs=[];outputs=[]
        for m in range(3):
            graph=torch.npu.NPUGraph()
            with torch.npu.graph(graph,stream=stream):
                for j in range(repeats if m>0 else 1):out=call(m)
            graphs.append(graph);outputs.append(out)
        times=[[],[]]
        order=[1,2]
        for i in range(counts):
            change(i+12)
            graphs[0].replay()
            rng.shuffle(order)
            events={}
            for m in order:
                u,v=torch.npu.Event(enable_timing=True),torch.npu.Event(enable_timing=True)
                u.record();graphs[m].replay();v.record()
                events[m]=u,v
            stream.synchronize()
            compare(*outputs,('graph',i))
            if i>=4:
                for m,(u,v) in events.items():times[m-1].append(1000*u.elapsed_time(v)/repeats)
        print('BIAS_RESULT',json.dumps(dict(dtype=str(dt),positions=str(pi),index_dtype=str(ithe),cache=str(cty),rows=rows,pad=pad,seed=seed,eager=12,
             replay=counts,repeats=repeats,steps=5,vocab=vocab,medians=list(map(statistics.median,times)),us=times)),flush=True)
if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable Python assertions')
    torch.npu.set_device(0)
    stream=torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):check(stream)
