"""同一设备上验证八个逻辑分片的映射和掩码。传输时延不在这里测。"""
import numpy as np
import torch,torch_npu,json,statistics
H=5120


def packet(x,ids,mask):
    n,k=ids.shape
    peak=np.max(np.abs(x),axis=1)
    gain=np.float32(127)/np.where(peak>0,peak,np.float32(127))
    q=np.rint(x*gain[:,None]).astype(np.int8)
    q[mask==0]=0
    p=np.zeros((n,H+32),np.int8)
    p[:,:H]=q
    meta=p[:,H:].view(np.int32)
    meta[:,0]=np.where((mask>0)&(peak>0),np.float32(1)/gain,np.float32(0)).view(np.int32)
    meta[:,1]=mask
    meta[:,2:]=-1
    meta[mask!=0,2:2+k]=ids[mask!=0]
    return p


def receive(p,k,r):
    h=p[:,H:].view(np.int32)
    e=48 if k==6 else 16
    ids=h[:,2:2+k].ravel()
    owned=np.flatnonzero((ids//e)==r)
    order=owned[np.argsort(ids[owned],kind='stable')]
    index=np.full(ids.shape,-1,np.int32)
    index[order]=np.arange(len(order))
    g=np.bincount(ids[owned]%e,minlength=e).astype(np.int32)
    return p[order//k,:H],h[order//k,0],g,index.reshape(8,-1,k)


def sample(b,k,z):
    e,t=(48,6) if k==6 else (16,5)
    w=(t*b+7)//8
    n=8*w
    rng=np.random.default_rng(900+b*11+k*777+z)
    x=torch.from_numpy(rng.standard_normal((n,H),dtype=np.float32)).bfloat16().float().numpy()
    if z==1:
        # 每一行固定 BF16 尾数，覆盖精确半整数。
        x=np.minimum(np.maximum(x,np.float32(-1.)),np.float32(1.))
        x[:,0]=1.+(np.arange(n)%128)/128.
        x[:,1]=np.float32(.5)
    if z==2:
        x[0]=0
    ids=np.array([rng.choice(e*8,k,replace=False)for _ in range(n)],dtype=np.int32)
    if z==2:ids[:]=np.arange(k)
    mask=(np.arange(n)<b*t).astype(np.int32)
    if z==3:mask[1::3]=0
    ids[mask==0]=-1
    p=packet(x,ids,mask)
    return (torch.from_numpy(x).bfloat16().npu(),torch.from_numpy(ids).npu(),torch.from_numpy(mask).npu()),p


def compare_packet(value,expected):
    actual=value.cpu().numpy()
    assert actual.shape==expected.shape and actual.dtype==expected.dtype
    q=int(np.count_nonzero(actual[:,:H]!=expected[:,:H]))
    a,b=[z[:,H:].view(np.int32)for z in (actual,expected)]
    return [q,int(np.count_nonzero(a[:,0]!=b[:,0])),int(np.count_nonzero(a[:,1:]!=b[:,1:]))]


def compare_recv(result,ref):
    q,s,g,inv=[x.cpu()for x in result]
    rows=len(ref[1])
    got=[q[:rows].numpy(),s[:rows].view(torch.int32).numpy(),g.numpy(),inv.numpy()]
    assert all(a.shape==b.shape and a.dtype==b.dtype for a,b in zip(got,ref,strict=True))
    return [int(np.count_nonzero(a!=b))for a,b in zip(got,ref,strict=True)]


def run():
    from pathlib import Path
    torch.ops.load_library(str(Path(__file__).resolve().parent / 'lib' / 'route_op.so'))
    op=torch.ops.lx_route
    stream=torch.npu.Stream()
    rows=[]
    with torch.npu.stream(stream):
        for k in (6,3):
            for b in (1,2,4,8):
                inputs=[sample(b,k,z)for z in range(4)]
                work=[x.clone()for x in inputs[0][0]]
                n=len(work[0])
                def full():
                    p=op.pack(*work)
                    return p,[op.recv(p,i,k)for i in range(8)]
                def check(pair,z):
                    pack,out=pair
                    ref=inputs[z][1]
                    errors=compare_packet(pack,ref)
                    counts=np.zeros(4,dtype=np.int64)
                    # 与当前收到的实际包核对分组，避免把上游量化差异误算到寻址。
                    actual=pack.cpu().numpy()
                    for r,x in enumerate(out):
                        counts+=compare_recv(x,receive(actual,k,r))
                    rows.append([k,b,z,*errors,*counts.tolist()])
                check(full(),0)
                graph=torch.npu.NPUGraph()
                with torch.npu.graph(graph,stream=stream):
                    seen=full()
                for z in (0,1,2,3,0):
                    for a,d in zip(work,inputs[z][0],strict=True):a.copy_(d)
                    graph.replay()
                    stream.synchronize()
                    check(seen,z)
        print('ROUTE',json.dumps(dict(cases=len(rows),checks=rows)),flush=True)
        assert not any(any(v[3:])for v in rows)
        for bad in (-1,8):
            try:op.recv(seen[0],bad,3)
            except RuntimeError:pass
            else:raise ValueError('越界分片未拦截')
        print('ROUTE_OK',flush=True)


if __name__=='__main__':
    with torch.inference_mode():run()
