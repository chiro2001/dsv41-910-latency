"""Fuse short-context C1/C2 publication, keeping the original projections."""
import ctypes as ct
from pathlib import Path
import json,os,random,statistics as st
from types import SimpleNamespace as NS
import torch
import torch_npu
import qkv
from mix import ptr


class Publish:
    def __init__(self,stream,mode):
        assert os.environ['TASK_QUEUE_ENABLE']=='0' and mode in range(8)
        self.stream=stream.npu_stream
        self.mode=mode
        self.project=None
        self.fn=ct.CDLL(str(Path('libcompressed.so').resolve())).lx_compress
        self.fn.argtypes=[ct.c_void_p,ct.c_int,ct.c_int,ct.POINTER(ct.c_void_p)]
        self.fn.restype=None
        qkv.initialize()

    def put(self,a,value,step):
        r=a.ratio
        assert r in (1,2) and value.shape==(6,r*512) and step.positions.shape==(6,)
        assert step.positions.dtype==torch.int32 and a.comp_gamma.dtype==torch.bfloat16
        assert a.long.ndim==2 and a.long.shape[1]==512 and a.long.dtype==torch.bfloat16
        if r==2:
            ring=a.ring
            assert ring.shape==(32,1024) and ring.dtype==value.dtype==torch.float32
            rope=step.pair_rope
        else:
            assert value.dtype==torch.bfloat16
            ring=value
            rope=step.rope[True]
        assert all(z.dtype==torch.float32 and z.numel()==(6//r)*64 for z in rope[:2])
        args=(value,a.comp_gamma,ring,step.positions,*rope[:2],qkv._lut,a.long)
        assert all(z.device==value.device and z.is_contiguous() for z in args)
        assert torch.npu.current_stream().npu_stream==self.stream
        self.fn(self.stream,r,self.mode,ptr(*args))

    def __call__(self,a,x,step):
        assert a.plan.strict_c2 and not a.plan.keep_index and not step.draft
        if a.ratio==1:value=a.plan.mm(x,a.fc)
        elif self.project:value=self.project(x.float(),a.c2_bank)
        else:value=x.float()@a.fc
        self.put(a,value,step)


def ref(p,a,x,stp):
    if a.ratio==2:
        p.scatter(a.ring,stp.pair_write,x)
        parts=a.ring.index_select(0,stp.pair_read).view(3,2,2,512)
        value,score=parts.unbind(2)
        z=(score.softmax(1)*value).sum(1).to(torch.bfloat16)
        slots,rope=stp.pair_slots,stp.pair_rope
    else:
        z,slots,rope=x,stp.positions.view(-1,1),stp.rope[True]
    p.scatter(a.long,slots,p.rotary(p.rms(z,a.comp_gamma),rope))


@torch.inference_mode()
def check(stream):
    from attention.attention910 import AttentionPlan
    seed=7353
    torch.manual_seed(seed)
    rng=random.Random(seed)
    p=AttentionPlan('npu:0',tp=8,max_len=512,nz='kn')
    starts=[0,1,6,4,15,30,31,32,33,60,62,64,63,125,126,127,128,129,126,255,254,257,301,505,506]
    starts+=[rng.randrange(507) for _ in range(103)]
    positions=torch.arange(6,device='npu',dtype=torch.int32)
    step=p.prepare(positions)
    def update(start):
        positions.copy_(p.offsets+start)
        geo=p.geometry[start]
        step.positions.copy_(positions)
        step.pair_write.copy_(geo[:6].view(6,1))
        step.pair_read.copy_(geo[6:12])
        step.pair_slots.copy_(geo[12:15].view(3,1))
        for j in range(2):
            step.pair_rope[j].copy_(p.tables[True][j].index_select(0,geo[15:18]).view(3,1,1,64))
            step.rope[True][j].copy_(p.tables[True][j].index_select(0,positions).view(6,1,1,64))
    def empty(r):
        return NS(ratio=r,comp_gamma=torch.empty(512,dtype=torch.bfloat16,device='npu'),
                  ring=torch.empty((32,1024),device='npu'),long=torch.empty((512//r,512),dtype=torch.bfloat16,device='npu'))
    modes={-1:lambda a,x,t:ref(p,a,x,t)}
    modes.update({i:Publish(stream,i).put for i in range(8)})
    values=[torch.empty(6,1024,device='npu') for _ in range(3)]
    values.append(torch.empty(6,512,dtype=torch.bfloat16,device='npu'))
    cases={k:[empty(r) for r in (2,2,2,1)] for k in modes}
    def fill(j):
        for z in values:z.normal_(std=(1.,.2,2.,8.,.001)[j%5])
        for i in range(4):
            a=cases[-1][i]
            if j<0:
                a.ring.normal_()
                a.long.normal_()
            if j%3:a.comp_gamma.fill_(1.)
            else:a.comp_gamma.normal_(1.,.2)
            for k in modes:
                if k!=-1:
                    o=cases[k][i]
                    if j<0:
                        o.ring.copy_(a.ring)
                        o.long.copy_(a.long)
                    o.comp_gamma.copy_(a.comp_gamma)
    def run(k):
        for i,a in enumerate(cases[k]):modes[k](a,values[i],step)
    fill(-1)
    # Amortize host replay overhead. All 32 writes are idempotent,
    # including the odd-position ring read from the preceding slot.
    copies=32
    graphs={}
    for k in modes:
        run(k)
        stream.synchronize()
        g=torch.npu.NPUGraph()
        with torch.npu.graph(g,stream=stream):
            for _ in range(copies):run(k)
        graphs[k]=g
    fill(-1)
    ms={k:[] for k in modes}
    diffs={k:[0,0] for k in modes}
    checks=0
    for j,start in enumerate(starts):
        update(start)
        fill(j)
        order=list(graphs)
        rng.shuffle(order)
        ev={}
        for k in order:
            a,b=torch.npu.Event(enable_timing=True),torch.npu.Event(enable_timing=True)
            a.record()
            for _ in range(3):graphs[k].replay()
            b.record()
            ev[k]=a,b
        stream.synchronize()
        for k,(a,b) in ev.items():ms[k].append(round(a.elapsed_time(b)*1000/(3*copies),5))
        for i,want in enumerate(cases[-1]):
            slots=slice(start//want.ratio,start//want.ratio+6//want.ratio)
            z=want.long[slots].cpu()
            assert torch.isfinite(z).all()
            checks+=z.numel()
            if i<3:r=want.ring.cpu()
            for k in modes:
                if k==-1:continue
                a=cases[k][i]
                if i<3:assert torch.equal(r,a.ring.cpu()),(j,k,'ring')
                got=a.long[slots].cpu()
                diffs[k][want.ratio-1]+=int((z!=got).sum())
                if j%16==0 or j==len(starts)-1:
                    # The whole cache must agree as well for accepted modes.
                    if not any(diffs[k]):
                        assert torch.equal(want.long.cpu(),a.long.cpu()),(j,k,'long')
        if j in (0,16,31,63,127):print('publish checked',j,checks,diffs,flush=True)
    for k,us in ms.items():
        print(json.dumps(dict(mode=k,seed=seed,diffs=diffs[k],elements=checks,copies=copies,median=st.median(us),us=us)),flush=True)
    assert [k for k in modes if k>=0 and not any(diffs[k])]


if __name__=='__main__':
    import tprun
    tprun.load()
    s=torch.npu.Stream()
    s.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(s):check(s)
