"""双请求环形控制量。合成真实 6+2042 边界、偏移、PAD 及不同表步长。"""
import torch as t,torch_npu,sys,csv
from .pair import load_pair
from .ring_summary import FIELDS,export,summarize
records=[]
assert t.npu.device_count()==1
N=2048
ids=t.arange(N,device='npu')
kernel=load_pair()


def note(kind,**kw):
    records.append(dict(kind=kind,**kw))


def sample(a,b,end,width,odd):
    q=t.tensor([0,6,end],dtype=t.int32,device='npu')
    seq=t.tensor([131072+odd+6,110268+end-6],dtype=t.int32,device='npu')
    pos=t.where(ids<6,131072+odd+ids,110268+ids-6)
    table=t.full((2,width),43,device='npu',dtype=t.int32)
    table[:,0].copy_(t.tensor([a,b],dtype=t.int32,device='npu'))
    return q,seq,pos,table


def alloc():
    return (t.full((5,2),-13,device='npu',dtype=t.int32),t.empty(N,device='npu',dtype=t.bool),
            t.full((N,),-41,device='npu',dtype=t.int64))


def reference(q,seq,pos,blocks,ring,complete,source):
    left,right=q[:-1],q[1:]
    slots=blocks[:,0]
    live=(t.arange(2,device='npu')<2)&(slots>0)
    n=t.where(live,(right.clamp_max(N)-left).clamp_min(0),0)
    ring[0].copy_((seq-(right-left)).clamp_min(0))
    ring[1].copy_(n)
    ring[2].copy_(left)
    ring[3].copy_(left)
    ring[4].copy_(t.where(n>0,slots,0))
    keep=t.arange(N,device='npu')<q[2].clamp_max(N)
    has=t.zeros(N,dtype=t.bool,device='npu')
    owners=t.searchsorted(right,ids.int(),right=True).clamp_max(1)
    has.copy_(slots[owners]>0)
    ok=(pos.remainder(2)==1)&keep&has
    complete.copy_(ok)
    source.copy_(t.where(ok,pos-1,t.zeros_like(pos)))


def fused(q,seq,pos,blocks,ring,complete,source):
    kernel(q,seq,pos,blocks,ring,complete,source,q.stride(0),seq.stride(0),pos.stride(0),blocks.stride(0))


def same(a,b):
    assert all(t.equal(x,y)for x,y in zip(a,b,strict=True))


def run():
    ref,got=alloc(),alloc()
    cases=0
    for a in (-1,7):
        for b in (0,221):
            for end in (6,7,2001,2048):
                for width in (3,1024):
                    for odd in (0,1):
                        args=sample(a,b,end,width,odd)
                        reference(*args,*ref)
                        fused(*args,*got)
                        same(ref,got)
                        cases+=1
    note('exact',cases=cases,elements=cases*(N*2+10))
    args=sample(57,13,N,1024,1)
    funcs={'base':lambda:reference(*args,*ref),'one':lambda:fused(*args,*got)}
    times={'base':[],'one':[]}
    for _ in range(20):
        for f in funcs.values():f()
    t.npu.synchronize()
    reps=64
    for key in ('base','one','one','base')*3:
        fn=funcs[key]
        start,stop=t.npu.Event(enable_timing=True),t.npu.Event(enable_timing=True)
        start.record()
        for _ in range(reps):fn()
        stop.record()
        stop.synchronize()
        times[key].append(start.elapsed_time(stop)*1000/reps)
    same(ref,got)
    note('timed',reps=reps,times=times)
    note('done')


if __name__=='__main__':
    with t.inference_mode():
        run()
    rows=list(export(records,2))
    summarize(rows,2)
    w=csv.DictWriter(sys.stdout,fieldnames=FIELDS,lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
