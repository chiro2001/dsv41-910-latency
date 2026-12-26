"""Single-DIE W1 replay. The kernel reads the unchanged ModelSlim NZ bytes."""
import ctypes as ct
from pathlib import Path
import os
from statistics import mean,median
import json,random
import numpy as np
import torch,torch_npu

def func(path,name):
    fn=getattr(ct.CDLL(str(path.resolve())),name)
    fn.argtypes=[ct.c_void_p]*6+[ct.c_int]
    fn.restype=None
    return fn

@torch.inference_mode()
def run(s):
    assert os.environ['TASK_QUEUE_ENABLE']=='0'
    base=func(Path(os.getenv('NZ8_LIB','libnz8.so')),'nz8_up')
    new=func(Path(__file__).resolve().with_name('libnz_resident.so'),'nz_resident')
    modes=[-1,*range(17),*range(24,41)]
    layers=40
    seed,count,banks=4893,32,40
    rng=random.Random(seed)
    g=torch.Generator(device='npu').manual_seed(seed)
    labels=torch.tensor(np.load('routes.npz')['target128'][:count].astype(np.int32),device='npu')
    assert labels.shape==(count,40,36) and labels.min()>=0 and labels.max()<384
    ids=torch.empty((layers,40),device='npu',dtype=torch.int32)
    q=torch.empty((layers,6,5120),device='npu',dtype=torch.int8)
    def change(i):
        ids[:,:36].copy_(labels[i%count])
        q.random_(-128,128,generator=g)
    change(0)
    scales=((torch.rand((banks,384,576),device='npu',generator=g)*.4+.8)/(4.61*5120**.5)).view(torch.int32).long()
    # Arbitrary bytes cover both nibbles in each 32-byte NZ row.
    weights=[torch.randint(-128,128,(384,9,5120,32),device='npu',dtype=torch.int8,generator=g) for _ in range(banks)]
    args=[(s.npu_stream,q[i].data_ptr(),ids[i].data_ptr(),weights[i%banks].data_ptr(),scales[i%banks].data_ptr()) for i in range(layers)]
    def match(y,ref,tag):
        y=y.cpu()
        if not torch.equal(y,ref):
            diff=(y!=ref)
            ix=tuple(diff.nonzero()[0].tolist())
            raise AssertionError((tag,int(diff.sum()),ix,float(y[ix]),float(ref[ix])))
    s.synchronize()
    print('weights',banks,'layers',layers,'modes',len(modes),'routes',count,flush=True)
    graphs={};results={};times={}
    for mode in modes:
        fn=base if mode==-1 else new
        m=2 if mode==-1 else mode
        out=torch.full((layers,72,576),float('nan'),device='npu',dtype=torch.float16)
        calls=[(*arg,out[i].data_ptr(),m) for i,arg in enumerate(args)]
        for z in calls:fn(*z)
        s.synchronize()
        if mode==-1:
            ref=out.cpu()
            assert torch.isfinite(ref).all()
        else: match(out,ref,mode)
        graph=torch.npu.NPUGraph()
        with torch.npu.graph(graph,stream=s):
            for z in calls:fn(*z)
        graphs[mode]=graph
        results[mode]=out
        times[mode]=[]
    order=modes[:];checked=0
    print('capture done',flush=True)
    for i in range(-5,count):
        change(i)
        events={}
        rng.shuffle(order)
        for mode in order:
            start=torch.npu.Event(enable_timing=True);end=torch.npu.Event(enable_timing=True)
            start.record();graphs[mode].replay();end.record()
            events[mode]=(start,end)
        s.synchronize()
        if i<0:continue
        ref=results[-1].cpu()
        assert torch.isfinite(ref).all()
        for m,(a,b) in events.items():
            times[m].append(round(a.elapsed_time(b),6))
            if m!=-1:match(results[m],ref,(m,i))
        checked+=ref.numel()
        if i%16==0:print('compared',i,checked,flush=True)
    for m in modes:
        v=times[m]
        print('NZSTAT',json.dumps(dict(seed=seed,banks=banks,mode=m,layers=layers,checked=checked,mean=mean(v),median=median(v),
            wins=sum(a<b for a,b in zip(v,times[-1])),ms=v)),flush=True)
    print('best',[(k,round(mean(times[k]),4)) for k in sorted(modes,key=lambda k:mean(times[k]))[:6]],'base',round(mean(times[-1]),4),flush=True)
if __name__=='__main__':
    torch.npu.set_device(0)
    s=torch.npu.Stream()
    s.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(s):run(s)
