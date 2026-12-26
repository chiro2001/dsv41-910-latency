"""Two training-free mHC input widths. Compare every tensor returned by both implementations."""
import ctypes as C
from pathlib import Path
from statistics import median,mean
import json,os,random
import torch,torch_npu
P,I=C.c_void_p,C.c_int
def op(lib,key):
    f=getattr(C.CDLL(str(Path(lib).resolve())),key)
    f.restype=None
    f.argtypes=[P,I,I,I,P]
    return f

@torch.inference_mode()
def run(stream,n):
    layers=39 if n==6 else 3
    seed=int(os.getenv('SEED',6391))+n
    g=torch.Generator(device='npu').manual_seed(seed)
    stages=int(os.getenv('COUNT',64))
    rng=random.Random(seed)
    old=op('../../qkv/build/libboundary_mix.so','roll')
    new=op(os.getenv('LIB','../../qkv/build/librollp.so'),os.getenv('SYM','roll_piece'))
    def fresh(*size,dt=torch.float32):
        return torch.empty(layers,*size,dtype=dt,device='npu')
    bt=torch.bfloat16
    x=fresh(n,5120,dt=bt)
    r=fresh(n,4,5120,dt=bt)
    pre=fresh(n,4)
    post=fresh(n,4)
    comb=fresh(n,4,4)
    w=fresh(24,20480).normal_(0.,.002,generator=g)
    scale=fresh(3).uniform_(.75,1.25,generator=g)
    base=fresh(24).normal_(0.,.25,generator=g)
    gamma=fresh(5120,dt=bt).uniform_(.5,1.5,generator=g)
    b=fresh(19,160,96,32,dt=torch.int8).random_(-127,128,generator=g)
    ws=fresh(1792,dt=bt).uniform_(.0001,.0005,generator=g)
    tmp=fresh(n*(20480+20*32)+20*256)
    def fill(i):
        x.normal_(0,1,generator=g)
        r.normal_(0,1,generator=g)
        pre.uniform_(0,1,generator=g)
        post.uniform_(0,2,generator=g)
        comb.uniform_(0,.5,generator=g)
        if i==0:x.zero_()
        if i==1:r.zero_()
        if i==2:x.fill_(1);r.fill_(-1)
        if i==3:r[0].fill_(.03125)
    modes=[-1]+[int(v) for v in os.getenv('MODES','0,1,2,3,4,5,6,7,8,9,10,11').split(',')]
    def setup(k):
        values=[torch.empty_like(u) for u in (r,x,post,comb,pre)]
        q=fresh(n,5120,dt=torch.int8)
        sx=fresh(n)
        ab=fresh(n,1792,dt=bt)
        raw=fresh(n,1792,dt=torch.int32)
        all_args=(x,r,pre,post,comb,w,scale,base,gamma,*values,tmp,q,sx,b,raw,ws,ab)
        handles=[(P*21)(*(v[j].data_ptr() for v in all_args)) for j in range(layers)]
        fn=old if k<0 else new
        mode=7 if k<0 else k
        st=stream.npu_stream
        def invoke():
            for a in handles:fn(st,n,1,mode,a)
        return invoke,(*values,q,sx,raw,ab)
    tests={k:setup(k) for k in modes}
    def check(tag):
        for j,v in enumerate(tests[-1][1]):
            ref=v.cpu()
            if v.is_floating_point():assert torch.isfinite(ref).all(),(tag,j)
            for k in modes[1:]:
                y=tests[k][1][j].cpu()
                if not torch.equal(ref,y):
                    mask=(ref!=y)
                    a=tuple(mask.nonzero()[0].tolist())
                    raise AssertionError((tag,n,k,j,int(mask.sum()),a,ref[a],y[a]))
    for i in range(5):
        fill(i)
        for k in modes:
            tests[k][0]()
            if i==0:
                stream.synchronize()
                print('launched',k,flush=True)
        check(i)
    graphs={}
    rounds=1 if n==6 else 16
    for k in modes:
        graph=torch.npu.NPUGraph()
        with torch.npu.graph(graph,stream=stream):
            for _ in range(rounds):tests[k][0]()
        graphs[k]=graph
    times={k:[] for k in modes}
    for i in range(stages+4):
        fill(i+5)
        events={}
        for k in rng.sample(modes,len(modes)):
            u=torch.npu.Event(enable_timing=True);v=torch.npu.Event(enable_timing=True)
            u.record();graphs[k].replay();v.record()
            events[k]=u,v
        stream.synchronize();check(('replay',i))
        if i>=4:
            for k,(u,v) in events.items():times[k].append(u.elapsed_time(v)/rounds)
    for k,ms in times.items():
        print('MEAN',n,k,round(mean(ms),5),round(median(ms),5),sum(t<r for t,r in zip(ms,times[-1])),flush=True)
        print('ROLL_RESULT',json.dumps(dict(seed=seed,n=n,layers=layers,mode=k,ms=ms,avg=mean(ms),p50=median(ms),
              eager=5,rounds=rounds,graph=stages+4,items=[t.numel()*(stages+9) for t in tests[-1][1]])),flush=True)

if __name__=='__main__':
    torch.npu.set_device(0)
    torch.set_num_threads(2)
    st=torch.npu.Stream()
    st.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(st):run(st,6);run(st,5)
