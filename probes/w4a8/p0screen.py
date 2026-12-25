"""Paired microbenchmark of independent projection kernels, 40 layers per sample."""
import torch,torch_npu as n
import json,random,statistics as st
import p0,tprun
@torch.inference_mode()
def project(k,stream):
    gen=torch.Generator(device='npu').manual_seed(1225)
    nw=640 if k==5120 else 5120
    base=(320,2) if k==5120 else (512,4)
    widths=p0.upcols if k==5120 else p0.downcols
    cases=[(None,base[1])]+[(i,0) for i in range(len(widths))]
    if k==5120:cases+=[(i,s) for i in [0,1,2,6] for s in (2,4)]
    layers,count=40,40
    tags=p0.routes(count)
    buf=tags[0].clone()
    bits=torch.randint(-128,128,(layers,36,k),device='npu',dtype=torch.int8,generator=gen)
    weights=[]
    for i in range(3):
        w,s,b=tprun._w4(384,k,nw,'npu:0',gen)
        values={None:w}
        for width in sorted(set(widths)):
            values[width]=p0.pack(w,width)
        weights.append((values,s))
        stream.synchronize()
        print('bank',k,i,flush=True)
    def run(i,sched):
        out=[]
        for layer in range(layers):
            w,s=weights[layer%len(weights)]
            if i is None:
                out.append(torch.ops.lx_a3_stream.gemm(bits[layer],buf[layer],w[None],s,base[0],sched))
            else:
                out.append(torch.ops.lx_p0_stream.gemm(bits[layer],buf[layer],w[widths[i]],s,i,sched))
        return out
    graphs={}
    for variant in cases:
        print('capture',k,variant,flush=True)
        run(*variant)
        stream.synchronize()
        g=torch.npu.NPUGraph()
        with torch.npu.graph(g,stream=stream):out=run(*variant)
        graphs[variant]=g,out
    rng=random.Random(831)
    order=cases[:]
    times={key:[] for key in order}
    for j in range(-5,count):
        rng.shuffle(order)
        buf.copy_(tags[j])
        ev={}
        for key in order:
            a,b=torch.npu.Event(enable_timing=True),torch.npu.Event(enable_timing=True)
            a.record()
            graphs[key][0].replay()
            b.record()
            ev[key]=a,b
        stream.synchronize()
        if j in (-5,0,count-1):
            ref=torch.stack(graphs[cases[0]][1]).cpu()
            for key in cases[1:]:
                got=torch.stack(graphs[key][1]).cpu()
                assert torch.equal(got,ref),(k,key,int((got!=ref).sum()))
            print('checked',k,j,ref.numel(),flush=True)
        if j>=0:
            for key,(a,b) in ev.items():times[key].append(round(a.elapsed_time(b),6))
    for key,x in sorted(times.items(),key=lambda t:st.mean(t[1])):
        print(json.dumps(dict(k=k,mode=key,avg=st.mean(x),median=st.median(x),ms=x)),flush=True)
p0.load()
stream=torch.npu.Stream()
with torch.npu.stream(stream):
    project(5120,stream)
    project(320,stream)
