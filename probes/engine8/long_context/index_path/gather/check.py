"""复核非连续页表、4 GiB 两侧、C1/C2、配对次序和不满 512 行，时间只看完整图。"""
from pathlib import Path
import torch,torch_npu
import json,statistics as st
import numpy as np
PHYS=65536
WINDOW=1<<20
STRIDE=128
BASE=-1

def payload(rows):
    a=rows.astype(np.int64).reshape(-1,1)
    h=(a*2654435761)&0xffffffff
    col=np.arange(512,dtype=np.int32)[None,:]
    return ((np.where(col%2,h,h>>16)+col*37)&65535).astype(np.uint16).view(np.int16)

def cache():
    # 物理页表不重叠，每个物理槽每一列均可独立复算。
    x=torch.empty(PHYS,STRIDE,512,device='npu',dtype=torch.bfloat16)
    for start in range(0,PHYS,4096):
        for i in range(start,start+4096,256):
            arr=payload(np.arange(i*STRIDE,(i+256)*STRIDE))
            x[i:i+256].copy_(torch.from_numpy(arr).view(torch.bfloat16).reshape(256,STRIDE,512))
    torch.npu.synchronize()
    return x


def sample(b,ratio,end,pad,seed):
    gen=np.random.default_rng(seed)
    pitch=(end+127)//128
    assert b*pitch<=PHYS
    tbl=gen.permutation(PHYS)[:b*pitch].reshape(b,pitch)
    seq=end-np.arange(b)*17
    counts=np.tile([0,1,63,129,510,511] if pad else [512]*6,b)
    ids=np.zeros((b*6,512),dtype=np.int32)
    expected=np.full((b*6,512,512),BASE,dtype=np.int16)
    above=0
    p=128//ratio
    for i,k in enumerate(counts):
        if not k:continue
        n=(seq[i//6]-5+i%6)//ratio
        a=gen.choice(n-1,k-1,replace=False)
        a=np.r_[np.sort(a),n-1]
        ids[i,:k]=a
        phys=tbl[i//6,a//p]*STRIDE+a%p
        above+=int(np.sum(phys*1024>=1<<32))
        # 仅可合并的完整非末尾对按物理地址递增，保持原生 BF16 规约的顺序。
        for j in range(0,k-1,2):
            delta=(int(phys[j])-int(phys[j+1])-1)*1024
            if a[j+1]<n-1 and 0<=delta<2147483647:phys[j],phys[j+1]=phys[j+1],phys[j]
        v=payload(phys)
        if k==512:v=v.reshape(512,32,16).transpose(1,0,2).reshape(512,512)
        expected[i,:k]=v
    assert above>0
    table=np.zeros((b,WINDOW//128),dtype=np.int32)
    table[:,:pitch]=tbl
    return [torch.from_numpy(a.astype(np.int32)).npu()for a in (ids,table,seq,counts)],torch.from_numpy(expected),above


def case(x,b,ratio,end):
    modes=[0,1,2,5,6] if end==8192 else [1,2,3,4,5,6]
    # 0 是原始内核，传入每请求的子视图。其他模式使用 1M 固定行距。
    data,_,_=sample(b,ratio,end,True,31)
    ids,tbl,seq,counts=data
    outs={m:torch.empty((6*b,512,512),dtype=torch.bfloat16,device='npu')for m in modes}
    kv=x[:,:128//ratio]
    def run(m):
        op=torch.ops.lxr_ix_fetch.gather
        if m==0:
            for j in range(b):
                sl=slice(j*6,(j+1)*6)
                op(kv,ids[sl],tbl[j:j+1],outs[m][sl],seq[j:j+1],counts[sl],8192,ratio,0)
        else:op(kv,ids,tbl,outs[m],seq,counts,WINDOW,ratio,m)
    def capture(m,repeat):
        run(m)
        torch.npu.synchronize()
        g=torch.npu.NPUGraph()
        with torch.npu.graph(g):
            for _ in range(repeat):run(m)
        return g
    graphs={m:capture(m,1) for m in modes}
    above=0
    for seed,pad in enumerate((True,False,False)):
        xx,ref,high=sample(b,ratio,end,pad,19+seed)
        above+=high
        for a,v in zip(data,xx,strict=True):a.copy_(v)
        for m,g in graphs.items():
            outs[m].view(torch.int16).fill_(BASE)
            g.replay()
            torch.npu.synchronize()
            got=outs[m].cpu().view(torch.int16)
            diff=int((got!=ref).sum())
            if diff:
                print('DIFF',b,ratio,end,seed,m,diff,(got!=ref).nonzero()[0].tolist(),flush=True)
            assert diff==0
    print('CHECK',json.dumps(dict(b=b,ratio=ratio,end=end,modes=modes,tests=3,above=above)),flush=True)
    graphs={m:capture(m,16)for m in modes}
    def timed(g):
        start,end=torch.npu.Event(enable_timing=True),torch.npu.Event(enable_timing=True)
        start.record()
        for _ in range(4):g.replay()
        end.record()
        end.synchronize()
        return start.elapsed_time(end)*1000/64
    data_us=[]
    for i in range(30):
        seqm=modes[i%len(modes):]+modes[:i%len(modes)]
        if i//len(modes)%2:seqm.reverse()
        row={m:timed(graphs[m]) for m in seqm}
        data_us.append([row[m] for m in modes])
    for m in modes:assert torch.equal(outs[m].cpu().view(torch.int16),ref)
    print('TIMES',json.dumps(dict(b=b,ratio=ratio,end=end,modes=modes,medians=list(map(st.median,zip(*data_us))),us=data_us)),flush=True)


@torch.inference_mode()
def main():
    torch.npu.set_device(torch.npu.current_device())
    torch.set_num_threads(1)
    torch.ops.load_library(str(Path(__file__).resolve().parent/'lib/ix_fetch.so'))
    x=cache()
    for r in (1,2):
        for b in (1,2,4,8):
            for n in (8192,131072,WINDOW):case(x,b,r,n)
    print('VERDICT done')

if __name__=='__main__':
    if not __debug__:raise RuntimeError('需要启用断言')
    main()
