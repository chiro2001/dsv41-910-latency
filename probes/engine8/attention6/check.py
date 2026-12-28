"""Pair full paged attention with the validated implementation on shared strides."""
import random
from statistics import mean,median
import sys
from pathlib import Path

import torch
import torch_npu
from paged_reference import inverse_lut

if not __debug__ or torch.npu.device_count()!=1:
    raise RuntimeError('Use one visible device and leave assertions enabled')
torch.npu.set_device(0)
root = Path(__file__).resolve().parents[3]
torch.ops.load_library(str(root/'qkv/build/paged.so'))
ops={0:torch.ops.lxr_paged}
for workers in (2,1):
    torch.ops.load_library(str(Path(sys.argv[1])/str(workers)/'variant.so'))
    ops[workers]=getattr(torch.ops,f'attn6v{workers}')
print('ATTN6 reference=0, vectors per cube 2 or 1',torch.npu.get_device_name(0),flush=True)

@torch.inference_mode()
def run(r,sparse,stream):
    rng=random.Random(2123+r+int(sparse)*2)
    g=torch.Generator().manual_seed(5353)
    def rand(*shape):return torch.randn(shape,generator=g,dtype=torch.float32)
    def mk(*shape):return rand(*shape).bfloat16().npu()
    cache=mk(70,73856)[:,:65536].view(70,128,1,512)
    table=torch.randperm(64,generator=g,dtype=torch.int32).view(1,64).npu()
    ct=torch.randperm(64,generator=g,dtype=torch.int32).view(1,64).npu()
    src=mk(70,73856 if r==1 else 65536)[:,:65536//r].view(70,128//r,1,512)
    q=mk(6,8,512)
    sink=rand(8).npu()
    seq=torch.zeros(1,dtype=torch.int32,device='npu')
    ids=torch.zeros((6,512),dtype=torch.int32,device='npu')
    lens=torch.zeros((6,1),dtype=torch.int32,device='npu')
    cs=rand(6,1,1,128).npu()
    cos,sin=cs.split(64,-1)
    lut=inverse_lut('npu')
    def prepare(end,trim=False):
        seq.fill_(end)
        if sparse:
            samples=[]
            for j in range(6):
                visible=(end-5+j)//r
                length=min(visible,512 if not trim else rng.choice([0,1,2,15,28,32,33,63,64,65,115,127,128,129,130,158,255,256,319,321,451,511,512]))
                samples.append(sorted(rng.sample(range(visible),length)))
            lens.copy_(torch.tensor([[len(x)] for x in samples],dtype=torch.int32))
            ids.copy_(torch.tensor([x+[-1]*(512-len(x)) for x in samples],dtype=torch.int32))
        theta=rand(6,1,1,32).repeat_interleave(2,dim=-1)
        cos.copy_(theta.cos());sin.copy_(theta.sin())
        q.copy_((rand(6,8,512)*rng.choice([.1,.5,1.,4.,7.])).bfloat16())
        sink.copy_(rand(8)*4.)
    group=4 if r==1 else 6
    def launch(mod,reps):
        ys=[]
        for _ in range(reps):
            tile=None
            for j in range(group):
                if sparse:
                    y,nt=mod.group(q,cache,sink,seq,table,src,ct,r,ids,lens,cos,sin,lut,previous=tile)
                    if j==0:tile=nt
                else:y=mod.window(q,cache,sink,seq,table,src,ct,r,None,None,cos,sin,lut)
                ys.append(y)
        return ys
    graphs={}
    prepare(2048 if sparse else 257)
    for v,mod in ops.items():
        launch(mod,1);stream.synchronize()
        graph=torch.npu.NPUGraph()
        with torch.npu.graph(graph,stream=stream):
            ys=launch(mod,12)
        graphs[v]=(graph,ys)
    cases=[6,7,8,14,15,16,17,31,32,33,63,64,65,127,128,129,131,135,159,160,161,248,255,256,257,259,319,320,321,382,383,384,385,447,511,512,513,1023,1024,1025,1887,2048,2457,4097,8191,8192]
    cases=[e for e in cases if sparse or e<=512*r+r-1]
    cases.extend(rng.randint(6,8192 if sparse else 512*r+r-1) for _ in range(60))
    times={v:[] for v in ops}
    fails={v:0 for v in ops}
    for i in range(len(cases)+64):
        test=i<len(cases)
        end=cases[i] if test else rng.randint(2048,2559) if sparse else rng.randint(130,512)
        prepare(end,test and i%3==0)
        events=[]
        for v in rng.sample(list(graphs),len(graphs)):
            graph,ys=graphs[v]
            a,b=torch.npu.Event(enable_timing=True),torch.npu.Event(enable_timing=True)
            a.record(stream);graph.replay();b.record(stream)
            events.append((v,a,b))
        stream.synchronize()
        # Check all slots in one group, including the producer and every consumer.
        start=(i%12)*group
        def outputs(v):
            return torch.stack(graphs[v][1][start:start+group]).cpu().view(torch.uint8)
        ref=outputs(0)
        for v,a,b in events:
            candidate=outputs(v)
            if not torch.equal(ref,candidate):
                fails[v]+=1
                if fails[v]<3:print('MISMATCH',r,sparse,v,i,end,(ref!=candidate).sum().item(),flush=True)
            if not test:times[v].append(a.elapsed_time(b)*1000/(12*group))
    print('ATTENTION',r,sparse,len(cases)+64,{v:(round(mean(w),3),round(median(w),3),fails[v]) for v,w in times.items()},flush=True)
    assert not any(fails.values())
    print('PAIRED',r,sparse,'mean_us_v1_minus_v2',round(mean(times[1])-mean(times[2]),3),
          'wins_of_64',sum(x<y for x,y in zip(times[1],times[2])),flush=True)
st=torch.npu.Stream()
st.wait_stream(torch.npu.current_stream())
with torch.npu.stream(st):
    for sparse in (False,True):
        for ratio in (1,2):run(ratio,sparse,st)
