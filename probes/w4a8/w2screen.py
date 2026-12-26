"""Quick W2 timing to choose which layout to take into the 43-layer graph."""
import json
import random
import statistics as st

import torch
import torch_npu
from slot_gemm import SlotGemm
import p0
import tprun
from w2tile import TILES, Tile


@torch.inference_mode()
def screen():
    tprun.load()
    stream=torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        gen=torch.Generator(device='npu').manual_seed(612)
        layers,count=40,32
        tags=p0.routes(count)
        buf=tags[0].clone()
        bits=torch.randint(-128,128,(layers,36,320),dtype=torch.int8,device='npu',generator=gen)
        weights=[]
        for i in range(3):
            w,sc,_=tprun._w4(384,320,5120,'npu:0',gen)
            layout={0:w}
            for width in sorted(set(w for w,step in TILES if step)):
                layout[width]=p0.pack(w,width)
            weights.append((layout,sc))
            stream.synchronize()
            print('bank',i,flush=True)
        ops={'slots12':SlotGemm(stream,'12')}
        for variant in range(len(TILES)):
            for policy in (0,2,8,10):
                ops[f'w2_{variant}x{policy}']=Tile(stream,variant,policy)
        def run(op):
            out=[]
            for j in range(layers):
                layout,sc=weights[j%len(weights)]
                w=layout[getattr(op,'width',0)]
                out.append(op(bits[j],buf[j],w,sc,1024,4))
            return out
        for hits in (1,2,3,6):
            ids=torch.arange(36//hits,device='npu',dtype=torch.int32).repeat_interleave(hits)*256+hits
            layout,sc=weights[0]
            ref=ops['slots12'](bits[0],ids,layout[0],sc,1024,4).cpu()
            assert torch.isfinite(ref).all()
            for name,op in list(ops.items())[1:]:
                if hits==1:print("checking",name,flush=True)
                got=op(bits[0],ids,layout[op.width],sc,1024,4).cpu()
                assert torch.equal(got,ref),(name,hits,int((ref!=got).sum()))
            print('w2 checked',hits,len(ops)-1,ref.numel(),flush=True)
        graphs={}
        for name,op in ops.items():
            print("capture",name,flush=True)
            run(op)
            stream.synchronize()
            graph=torch.npu.NPUGraph()
            with torch.npu.graph(graph,stream=stream): out=run(op)
            graphs[name]=graph,out
        order=list(graphs)
        times={key:[] for key in order}
        rng=random.Random(1274)
        for j in range(-5,count):
            buf.copy_(tags[j])
            rng.shuffle(order)
            events={}
            for name in order:
                a,b=torch.npu.Event(enable_timing=True),torch.npu.Event(enable_timing=True)
                a.record()
                graphs[name][0].replay()
                b.record()
                events[name]=a,b
            stream.synchronize()
            if j in (0,count//2,count-1):
                ref=torch.stack(graphs['slots12'][1]).cpu()
                assert torch.isfinite(ref).all()
                for name,(_,out) in graphs.items():
                    if name=='slots12':continue
                    y=torch.stack(out).cpu()
                    assert torch.equal(y,ref),(j,name,int((y!=ref).sum()))
                print('screen checked',j,len(ops)-1,ref.numel(),flush=True)
            if j>=0:
                for key,(a,b) in events.items():
                    times[key].append(round(a.elapsed_time(b),6))
        for key,x in times.items():
            print(json.dumps(dict(mode=key,seed=612,avg=st.mean(x),p95=sorted(x)[30],ms=x)),flush=True)


if __name__=='__main__':
    screen()
