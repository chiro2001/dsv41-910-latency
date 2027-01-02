"""用合成权重、激活和位置表逐位检查旧版与批量版。"""
import json,statistics as st
from pathlib import Path
import torch,torch_npu

def weight(layer):
    g=torch.Generator().manual_seed(6729+layer)
    w=torch.randint(-127,128,(4096,1280),dtype=torch.int8,generator=g)
    a=(torch.rand(4096,generator=g)*.002+.0001).bfloat16()
    hw=(torch.randn(32,5120,generator=g)*.01).bfloat16()
    packed=w.view(8,2,256,40,32).transpose(2,3).contiguous().view(8,-1)
    return [t.npu()for t in (w,packed,a,hw)]


def sample(n,end):
    pos=torch.cat([torch.arange(end-6-137*j,end-137*j)for j in range(n//6)])
    angles=pos[:,None].float()*torch.linspace(.0001,1.,32).repeat_interleave(2)
    table=torch.cat([angles.cos(),angles.sin()],dim=1).npu()
    x=torch.randn(n,5120).bfloat16()
    qr=torch.randn(n,1280).bfloat16().npu()
    qi,qs=torch_npu.npu_dynamic_quant(qr)
    return [qi,qs,table[:,:64],table[:,64:],x.npu()]


def capture(fn,repeat):
    for i in range(3):fn()
    torch.npu.synchronize()
    g=torch.npu.NPUGraph()
    with torch.npu.graph(g):
        for j in range(repeat):y=fn()
    g.replay()
    torch.npu.synchronize()
    return g,y


def measure(g):
    a,b=torch.npu.Event(enable_timing=True),torch.npu.Event(enable_timing=True)
    a.record()
    for _ in range(8):g.replay()
    b.record()
    b.synchronize()
    return a.elapsed_time(b)*1000/256


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    torch.manual_seed(3266)
    torch.npu.set_device(torch.npu.current_device())
    torch.ops.load_library(str(Path(__file__).resolve().parent/'lib/ix_long.so'))
    idx=torch.arange(64,dtype=torch.int32)
    lut=torch.cat([4*(idx^1),(2*(idx%2)-1).float().view(torch.int32)]).npu()
    layers=(2,8,14,20,24,28,32,36)
    kernels={l:weight(l) for l in layers}
    for n in (6,12,24,48):
        data=sample(n,8192)
        params=[t.clone() for t in kernels[2]]
        def call(m,audit):
            w,p,ws,hw=params
            qi,qs,c,s,x=data
            def run(r):return torch.ops.lxr_ix_long.run(qi[r],qs[r],w if m==1 else p,ws,c[r],s[r],lut,x[r],hw,m,audit)
            if m:return run(slice(None))
            return [run(slice(i,i+6))for i in range(0,n,6)]
        def read(out,m):
            if not m:return [torch.cat([t[j].cpu() for t in out],dim=0) for j in range(5)]
            return [v.cpu() for v in out]
        def refresh(l,end):
            for a,b in zip(params,kernels[l],strict=True):a.copy_(b)
            for a,b in zip(data,sample(n,end),strict=True):a.copy_(b)
        def diff(a,b):
            assert a.shape==b.shape and a.dtype==b.dtype and torch.isfinite(a).all() and torch.isfinite(b).all()
            return int((a.view(torch.uint8)!=b.view(torch.uint8)).sum())
        cap=[capture(lambda:call(m,True),1)for m in (0,1,2)]
        errors=torch.zeros(2,5,dtype=torch.int64)
        for l in layers:
            for end in (8192,131072,1048576):
                refresh(l,end)
                for g,t in cap:g.replay()
                torch.npu.synchronize()
                r=[read(y,m)for m,(_,y)in enumerate(cap)]
                for i in range(2):errors[i]+=torch.tensor(list(map(diff,r[0],r[i+1])))
        print('CHECK',json.dumps(dict(n=n,tests=24,errors=errors.tolist())),flush=True)
        modes=[0]+[i+1 for i,z in enumerate(errors) if not z.any()]
        assert len(modes)==3, '存在位差，拒绝计时'
        graphs={m:capture(lambda:call(m,False),32)for m in modes}
        times=[]
        for j in range(18):
            refresh(layers[j%len(layers)],131072)
            for g,t in graphs.values():g.replay()
            torch.npu.synchronize()
            origin=read(graphs[0][1],0)
            for m in modes[1:]:
                assert not sum(map(diff,origin,read(graphs[m][1],m)))
            seq=modes[j%len(modes):]+modes[:j%len(modes)]
            if j%2:seq.reverse()
            vals={m:measure(graphs[m][0])for m in seq}
            times.append([vals[m]for m in modes])
        print('TIMES',json.dumps(dict(n=n,modes=modes,medians=list(map(st.median,zip(*times))),us=times)),flush=True)
    print('VERDICT done')

if __name__=='__main__':
    if not __debug__:raise RuntimeError('需要启用断言')
    main()
