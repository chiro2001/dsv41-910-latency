"""Paired warm replay with independent matrices to avoid L2 overestimates."""
import argparse
import json
import statistics
import time
import torch
import torch_npu as n
from . import Tile
from .plan import SPECS, SHAPES

def reference(x,w,ws,xs):
    return n.npu_quant_matmul(x,w,ws,pertoken_scale=xs,output_dtype=torch.bfloat16)

def capture(fn,count,repeat=1):
    s=torch.npu.Stream()
    s.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(s):
        for i in range(3):fn(i%count)
    s.synchronize()
    g=torch.npu.NPUGraph()
    with torch.npu.graph(g,stream=s):
        for _ in range(repeat):outputs=[fn(i) for i in range(count)]
    g.replay()
    torch.npu.synchronize()
    return g,outputs

def sample(graph,count):
    a,b=(torch.npu.Event(enable_timing=True) for _ in range(2))
    graph.replay()
    a.record()
    for _ in range(20):graph.replay()
    b.record()
    b.synchronize()
    return a.elapsed_time(b)*1000/(20*count)

def bench(shape,t,settings,options):
    k,d=SHAPES[shape]
    batches=options.batches
    depth=batches*options.repeat
    def rnd(*shape):
        return torch.randint(-127,128,shape,dtype=torch.int8,device='npu')
    def scales(*shape):
        return torch.rand(shape,dtype=torch.float32,device='npu')*0.0157
    x=rnd(batches,t,k)
    xs=scales(batches,t)
    ws=scales(batches,d).bfloat16()
    orig=[rnd(k,d) for _ in range(batches)]
    nz=[n.npu_format_cast(w,29) for w in orig]
    gold,expected=capture(lambda i:reference(x[i],nz[i],ws[i],xs[i]),batches,options.repeat)
    print(json.dumps(dict(shape=shape,t=t,batches=batches,stock=sample(gold,depth))))
    pack_map={}
    for spec in settings:
        started=time.perf_counter()
        tile=Tile.parse(spec)
        try:tile.widths(k,d)
        except AssertionError:continue
        fmt=tile.order if tile.order!='blocked' else (tile.parts,tile.bk)
        if fmt not in pack_map:
            pack_map[fmt]=[tile.pack(w) for w in orig]
        p=pack_map[fmt]
        fn=lambda i:tile.launch(x[i],p[i],ws[i],xs[i])
        _=fn(0)
        torch.npu.synchronize()
        trial,y=capture(fn,batches,options.repeat)
        def mismatches():
            return sum((u!=v).sum() for u,v in zip(expected,y)).item()
        wrong=[mismatches()]
        ref=[]; us=[]
        for r in range(options.rounds):
            x.copy_(rnd(*x.shape))
            xs.copy_(scales(*xs.shape))
            ws.copy_(scales(*ws.shape))
            for graph,arr in [(gold,ref),(trial,us)][::1-2*(r%2)]:
                arr.append(sample(graph,depth))
            wrong.append(mismatches())
        print(json.dumps(dict(shape=shape,t=t,batches=batches,spec=spec,mismatch=wrong,
                 stock_us=statistics.median(ref),trial_us=statistics.median(us),
                 ratio=statistics.median(us)/statistics.median(ref),elapsed=time.perf_counter()-started)))
        del trial,y
    del gold,expected
    torch.npu.synchronize()

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--batches',type=int,default=12)
    p.add_argument('--repeat',type=int,default=4)
    p.add_argument('--rounds',type=int,default=7)
    p.add_argument('--specs')
    p.add_argument('--shape',nargs='+',default=['qa','qb'])
    p.add_argument('--t',type=int,nargs='+',default=[6])
    args=p.parse_args()
    torch.manual_seed(731)
    torch.npu.set_device(0)
    torch.npu.config.allow_internal_format=True
    with torch.inference_mode():
        for shape in args.shape:
            for t in args.t:
                bench(shape,t,args.specs.split(',') if args.specs else SPECS[shape],args)
