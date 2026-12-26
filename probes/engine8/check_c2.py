"""Compare C2 BS1 ring metadata with the installed 0.35 state builder."""
from types import SimpleNamespace as NS
from statistics import median
import os,json
import torch
import torch_npu
import c2meta910
from vllm_ascend.attention.dsa_v41 import AscendDSAV41StateMetadataBuilder as B

@torch.inference_mode()
def trial(st,n,valid,rope):
    def new(size,dtype=torch.int32):return torch.empty(size,dtype=dtype,device='npu')
    common=NS(query_start_loc=new(2),block_table_tensor=new((1,64)))
    gen=torch.Generator(device='npu').manual_seed(9217)
    lens,pos=new(1),new(n,torch.int64)
    full=new((8192,1,1,128),torch.float32).normal_(0.,1.,generator=gen)
    tab=(full[...,:64],full[...,64:])
    refs=[]
    def setup():
        req=NS(cache_kind='compressor_state',positions=pos,seq_lens=lens,num_reqs=1,
               num_input_tokens=n,num_actual_reqs=1,num_actual_tokens=valid)
        views=NS(get=lambda xs,k:tuple(x[:k] for x in xs))
        o=NS(_build_compressor_metadata=True,_c2_ring_replay_views=views,_c2_token_replay_views=views,
             _supports_device_ops=rope,_uses_a5_packed_cache=False,_device_metadata_in_graph=True,
             _c2_ring_metadata=new(5),_c2_complete_mask=new(n,torch.bool),_c2_source_positions=new(n,torch.int64),
             _c2_source_cos=new((n,1,1,64),torch.float32),_c2_source_sin=new((n,1,1,64),torch.float32),
             common_v41_metadata={},_c2_full_source_rope=tab,_publish_task=lambda *a:refs.append(a[-1]))
        B._build_compressor_cache(o,common,req)
        fields=(req.c2_ring_metadata,req.c2_complete_mask,req.c2_source_positions,req.c2_source_cos,req.c2_source_sin)
        return o,tuple(x for x in fields if x is not None)
    v0,a=setup()
    v1,b=setup()
    fun=c2meta910.fast_runner(v1,refs[1])
    assert fun and len(a)==len(b)
    def fill(i):
        # Exercise missing blocks, padding, partial requests and the table limit.
        first=i%3 if i%4==1 else 0
        end=n if i%6<4 else (i%2)*max(n-1,1)
        block=[-1,0,1,75,199][i%5]
        length=[0,1,n-1,n,128,2048,8192][i%7]
        start=[0,1,2,126,511,2047,8192-n][(i//2)%7]
        common.query_start_loc.copy_(torch.tensor([first,end],dtype=torch.int32))
        common.block_table_tensor.fill_(block)
        pos.copy_(torch.arange(start,start+n,dtype=torch.int64))
        lens.fill_(length)
        for r in a:r.fill_(0)
        for r in b:r.fill_(1)
    def compare(i):
        for j,(u,v) in enumerate(zip(a,b)):
            if not torch.equal(u.cpu(),v.cpu()):raise ValueError((i,j,u.flatten()[:8],v.flatten()[:8]))
    for i in range(12):
        fill(i);refs[0]();fun();compare(i)
    reps=int(os.getenv('REPS',64))
    graphs=[]
    for f in [refs[0],fun]:
        g=torch.npu.NPUGraph()
        with torch.npu.graph(g,stream=st):
            for j in range(reps):f()
        graphs.append(g)
    times=[[],[]]
    count=int(os.getenv('COUNT',96))
    for i in range(count):
        fill(i+12)
        evs={}
        for j in (i%2,1-i%2):
            u=torch.npu.Event(enable_timing=True);v=torch.npu.Event(enable_timing=True)
            u.record();graphs[j].replay();v.record()
            evs[j]=u,v
        st.synchronize();compare(i+12)
        if i>=4:
            for j,(u,v) in evs.items():times[j].append(1000*u.elapsed_time(v)/reps)
    print('C2_RESULT',json.dumps(dict(n=n,valid=valid,rope=rope,graph=count,eager=12,reps=reps,
              checked=sum(t.numel() for t in a)*(12+count),medians=list(map(median,times)),us=times)),flush=True)

if __name__=='__main__':
    torch.npu.set_device(0)
    stream=torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        for n,valid,rope in [(6,6,True),(6,5,True),(5,5,True),(6,6,False),(5,3,False)]:trial(stream,n,valid,rope)
