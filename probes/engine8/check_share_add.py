import json
from pathlib import Path
from statistics import median
import random
import torch
import torch_npu

def check(t):
    dev='npu:0'
    g=torch.Generator(device=dev).manual_seed(8125+t)
    def f(*shape,dt=torch.float32):
        return torch.empty(shape,device=dev,dtype=dt)
    act=f(t,288,dt=torch.int8)
    w=f(20,9,256,32,dt=torch.int8)
    ws=f(5120,dt=torch.bfloat16)
    xs=f(t)
    residual=f(t,5120,dt=torch.bfloat16)
    def inputs(i):
        w.random_(-128,128,generator=g)
        act.random_(-128,128,generator=g)
        xs.uniform_(0.,.1,generator=g)
        ws.uniform_(-.2,.2,generator=g)
        residual.normal_(std=[.01,1,32,1024][i%4],generator=g)
    def run(merge,mode):
        if merge:
            return torch.ops.lxr_share8.down(act,w,ws,xs,mode,residual)
        return torch.ops.lxr_share8.down(act,w,ws,xs,mode)+residual
    def validate(x,y):
        a,b=x.cpu(),y.cpu()
        if a.dtype!=b.dtype or a.dtype!=torch.bfloat16 or a.shape!=b.shape or not torch.isfinite(a).all() or not torch.equal(a,b):
            raise ValueError((a.shape,b.shape,(a!=b).nonzero()[:5].tolist()))
        return a.numel()
    for mode in (1,3):
        checked=0
        for i in range(128):
            inputs(i)
            checked+=validate(run(False,mode),run(True,mode))
        graphs=[]
        repeats=64
        for merge in (False,True):
            graph=torch.npu.NPUGraph()
            with torch.npu.graph(graph,stream=stream):
                out=[run(merge,mode) for _ in range(repeats)]
            graphs.append((graph,out))
        order=random.Random(7850+t+mode)
        times=[[],[]]
        for i in range(68):
            inputs(i)
            events=[]
            for key in order.sample([0,1],2):
                a,b=torch.npu.Event(enable_timing=True),torch.npu.Event(enable_timing=True)
                a.record()
                graphs[key][0].replay()
                b.record()
                events.append((key,a,b))
            stream.synchronize()
            for key,a,b in events:
                if i>=4:times[key].append(a.elapsed_time(b)*1000/repeats)
            checked+=validate(graphs[0][1][i%repeats],graphs[1][1][i%repeats])
        print('ADD_RESULT', json.dumps(dict(t=t,mode=mode,repeats=repeats,checked=checked,us=times,medians=list(map(median,times)))),flush=True)

if __name__=='__main__':
    torch.npu.set_device(0)
    torch.ops.load_library(str(Path(__file__).resolve().parents[2]/'qkv/build/share8.so'))
    stream=torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.inference_mode(),torch.npu.stream(stream):
        for t in (6,5):
            check(t)
