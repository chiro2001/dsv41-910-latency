"""单设备模拟已经到达的专家返回，检查顺序、归属、掩码和图重放。"""
import torch,torch_npu,numpy as np,statistics,json
H=5120


def reference(packet,ids,weights,active):
    banks,w,k,h=packet.shape
    assert banks in (1,8) and ids.shape==weights.shape==(w,k)
    assert active.shape==(w,) and h==H
    y=np.zeros((w,H),dtype=np.float32)
    for r in range(w):
        if not active[r]:continue
        for j in range(k):
            e=48 if k==6 else 16
            owner=int(ids[r,j])//e if banks==8 else 0
            y[r]+=packet[owner,r,j]*weights[r,j]
    return torch.from_numpy(y).bfloat16()


def fixture(seed,w,k,banks):
    rng=np.random.default_rng(seed)
    raw=torch.from_numpy(rng.normal(size=(w*k*8,H)).astype(np.float32)).bfloat16()
    ids=torch.tensor(rng.integers(0,8*(48 if k==6 else 16),size=(w,k)),dtype=torch.int32)
    active=torch.ones(w,dtype=torch.int32)
    weights=torch.from_numpy(rng.random(size=(w,k),dtype=np.float32))
    if seed%2:
        active[-1]=0
        ids[-1].fill_(-1)
    table=torch.full((8,w,k),-1,dtype=torch.int32)
    for j in range(w*k):
        r,c=divmod(j,k)
        if active[r]:
            owner=0 if banks==1 else int(ids[r,c])//(48 if k==6 else 16)
            table[owner,r,c]=(j*17+3)%len(raw)
    packed=raw[table.long()]
    packed[table<0]=0
    y=reference(packed[:banks].float().numpy(),ids.numpy(),weights.numpy(),active.numpy())
    return [t.npu() for t in (raw,table,ids,weights,active)],packed,y


def exact(a,b):
    x=a.cpu()
    assert x.shape==b.shape and x.dtype==b.dtype==torch.bfloat16
    assert torch.equal(x.view(torch.int16),b.view(torch.int16))


def run():
    from pathlib import Path
    torch.ops.load_library(str(Path(__file__).resolve().parent / 'lib' / 'slots_op.so'))
    ops=torch.ops.lx_return
    st=torch.npu.Stream()
    rows=[]
    with torch.npu.stream(st):
        for k in (6,3):
            for w in ((1,2,3,6) if k==6 else (1,2,3,5)):
                for banks in (1,8):
                    sources=[]
                    for z in range(2):
                        data,packet,y=fixture(100+w*10+k*100+z,w,k,banks)
                        sources.append((data,packet,y))
                    original,packet,y=sources[0]
                    vals=[v.clone()for v in original]
                    def once(m):
                        raw,index,ids,p,active=vals
                        payload=ops.send(raw,index)
                        result=ops.fold(payload[:banks],ids,p,active,m)
                        return payload,result
                    for m in (4,8,16,20):
                        for old,new in zip(vals,sources[0][0],strict=True):old.copy_(new)
                        # 首先在普通流核验，再复用地址并跨代更改数据。
                        a,b=once(m)
                        exact(a,packet);exact(b,y)
                        graph=torch.npu.NPUGraph()
                        with torch.npu.graph(graph,stream=st):
                            for _ in range(12):a,b=once(m)
                        for data,ref,target in (sources[0],sources[1],sources[0]):
                            for old,new in zip(vals,data,strict=True):old.copy_(new)
                            graph.replay()
                            st.synchronize()
                            exact(a,ref);exact(b,target)
                        times=[]
                        for _ in range(11):
                            first,last=torch.npu.Event(enable_timing=True),torch.npu.Event(enable_timing=True)
                            first.record()
                            graph.replay()
                            last.record()
                            st.synchronize()
                            times.append(first.elapsed_time(last)*1000/12)
                        exact(a,packet);exact(b,y)
                        rows.append([k,w,banks,m,round(statistics.median(times),4),round(max(times),4)])
        vals[2].fill_(-1)
        vals[4].fill_(1)
        _,bad=once(4)
        assert torch.isnan(bad.cpu()).all()
        for m in (0,1,3,24):
            try:once(m)
            except RuntimeError:pass
            else:raise AssertionError('未拒绝非法分片')
    print('SLOTS',json.dumps(dict(cases=len(rows),reps=11,measurements=rows)),flush=True)


if __name__=='__main__':
    with torch.inference_mode():run()
