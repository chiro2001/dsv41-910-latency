"""单设备合成测试。只计环形控制、完成掩码和源位置。"""
import csv,sys
import torch as t,torch_npu
from .ring import load_kernel
from .ring_summary import FIELDS,export,summarize

if t.npu.device_count()!=1:
    raise RuntimeError('仅支持单设备独立测量')
records=[]
N=2048
idx=t.arange(N,dtype=t.int64,device='npu')
kernel=load_kernel()


def note(kind,**kwargs):
    records.append(dict(kind=kind,**kwargs))


def alloc():
    return (t.full((5,1),-33,device='npu',dtype=t.int32),
            t.empty(N,dtype=t.bool,device='npu'),t.full((N,),-11,device='npu',dtype=t.int64))


def inputs(block,end,offset):
    return (t.tensor([0,end],device='npu',dtype=t.int32),
            t.tensor([offset+end],device='npu',dtype=t.int32),idx+offset,
            t.tensor([[block,75]],device='npu',dtype=t.int32))


def eager(q,seq,pos,blocks,ring,complete,source):
    left=q[:1]
    right=q[1:]
    slots=blocks[:,0]
    live=(t.arange(1,device='npu')<1)&(slots>0)
    n=t.where(live,(right.clamp_max(N)-left).clamp_min(0),0)
    ring[0].copy_((seq-(right-left)).clamp_min(0))
    ring[1].copy_(n)
    ring[2].copy_(left)
    ring[3].copy_(left)
    ring[4].copy_(t.where(n>0,slots,0))
    stop=q[1].clamp_max(N)
    ids=t.arange(N,device='npu')
    valid=ids<stop
    has=t.zeros(N,dtype=t.bool,device='npu')
    owners=t.searchsorted(right,ids.int(),right=True).clamp_max(0)
    has.copy_(slots[owners]>0)
    ok=(pos.remainder(2)==1)&valid&has
    complete.copy_(ok)
    source.copy_(t.where(ok,pos-1,t.zeros_like(pos)))


def run():
    ref=alloc()
    got=alloc()
    cases=0
    for block in (-1,0,1,20127):
        for end in (0,1,1987,N):
            for offset in (0,1,129024,522240):
                args=inputs(block,end,offset)
                eager(*args,*ref)
                kernel(*args,*got)
                assert all(t.equal(x,y) for x,y in zip(ref,got,strict=True))
                cases+=1
    note('exact',cases=cases,elements=cases*(2*N+5))
    args=inputs(13,N,522240)
    funcs={'base':lambda:eager(*args,*ref),'one':lambda:kernel(*args,*got)}
    times={'base':[],'one':[]}
    for _ in range(20):
        for fn in funcs.values():fn()
    t.npu.synchronize()
    reps=64
    for key in ('base','one','one','base')*3:
        fn=funcs[key]
        a,b=t.npu.Event(enable_timing=True),t.npu.Event(enable_timing=True)
        a.record()
        for _ in range(reps):fn()
        b.record()
        b.synchronize()
        times[key].append(a.elapsed_time(b)*1000/reps)
    assert all(t.equal(x,y)for x,y in zip(ref,got,strict=True))
    note('timed',reps=reps,times=times)
    note('done')


if __name__=='__main__':
    with t.inference_mode():
        run()
    rows=list(export(records))
    summarize(rows)
    w=csv.DictWriter(sys.stdout,fieldnames=FIELDS,lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
