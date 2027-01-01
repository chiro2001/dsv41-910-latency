"""单设备合成数据。先覆盖边界，再交错比较未插桩的同形状写入。"""
import csv,sys,torch,torch_npu
from .packed import pack

N=2048
t=torch
records=[]


def note(kind,**kw):
    records.append(dict(kind=kind,**kw))


def reference(raw,pos,end,coords,flat,size,pair):
    src=raw
    if pair:
        src=t.where((raw>=0)&((raw+1)%2==0),raw//2,-1)
    ok=src>=0
    if pair:
        ok &= t.arange(N,device=raw.device)<end[0].clamp_max(N)
        ok &= pos.remainder(2)==1
    safe=src.clamp_min(0)
    coords[:,0].copy_(t.where(ok,t.div(safe,size,rounding_mode='floor'),-1))
    coords[:,1].copy_(t.where(ok,safe.remainder(size),-1))
    flat.copy_(t.where(ok,src,-1))


def timed(fn,reps):
    a,b=t.npu.Event(enable_timing=True),t.npu.Event(enable_timing=True)
    a.record()
    for _ in range(reps):fn()
    b.record()
    b.synchronize()
    return a.elapsed_time(b)*1000/reps


def data(k):
    idx=t.arange(N,dtype=t.int64)
    x=idx*1031+67*k
    x[::11]=-1
    x[73:80]=t.tensor([0,1,63,64,127,128,129])
    x[-5:]=t.tensor([2**29,2**29+1,2**31-2,2**31-1,-2147483648])
    p=idx+524288-2048
    p[77::17]+=1
    end=(0,1533,2048,2060)[k]
    cu=t.tensor([0,end],dtype=t.int32,device='npu')
    return x.int().npu(),p.npu(),cu[1:]


def target():
    xy=t.full((N+16,2),42,dtype=t.int32,device='npu')
    v=t.full((N+16,),43,dtype=t.int64,device='npu')
    return xy,v


def trial(size,pair,width):
    xy,v=target()
    xy0,v0=target()
    for k in range(4):
        x,p,cu=data(k)
        reference(x,p,cu,xy0[:N],v0[:N],size,pair)
        pack(x,p,cu,xy[:N],v[:N],size,pair,width)
        assert t.equal(xy,xy0) and t.equal(v,v0)
    note('exact',size=size,pair=pair,width=width,cases=4,elements=4*N*3)
    x,p,cu=data(2)
    av,bv,ac,bc=xy0[:N],v0[:N],xy[:N],v[:N]
    f=lambda:reference(x,p,cu,av,bv,size,pair)
    g=lambda:pack(x,p,cu,ac,bc,size,pair,width)
    for _ in range(12):f();g()
    t.npu.synchronize()
    times={'base':[],'one':[]}
    for key in ('base','one','one','base')*3:
        times[key].append(timed(f if key=='base'else g,40))
    assert t.equal(xy,xy0)and t.equal(v,v0)
    note('timed',size=size,pair=pair,width=width,reps=40,times=times)


if __name__=='__main__':
    from .summary import aggregate,export,HEADER
    if t.npu.device_count()!=1:raise RuntimeError('运行此微测只需一颗可见设备')
    with t.inference_mode():
        for size,pair in ((64,False),(64,True),(128,False)):
            for width in (256,128,512):trial(size,pair,width)
    note('done')
    rows=list(export(records))
    list(aggregate(rows))
    out=csv.DictWriter(sys.stdout,fieldnames=HEADER,lineterminator='\n')
    out.writeheader()
    out.writerows(rows)
