"""TP8 shared expert projections. Leave dynamic quantization and SwiGLU intact."""
import ctypes as ct
import os,json,random,statistics as st
from pathlib import Path
from types import SimpleNamespace

import torch
import torch_npu as n
from mix import ptr
from moe.fast_moe import _w8


def pack(w,width):
    k,d=w.shape
    assert (k,d) in ((5120,576),(288,5120)) and w.dtype==torch.int8
    z=n.npu_format_cast(w,2)
    return z.view(k//32,32,d//width,width).permute(2,0,3,1).contiguous()


class Share:
    def __init__(self,stream,up,down):
        assert os.environ['TASK_QUEUE_ENABLE']=='0' and up in range(-1,14) and down in range(-1,4)
        self.up,self.down=up,down
        self.width=0 if up<0 else (32 if up<6 else (48 if up<10 else 64))
        self.stream=stream.npu_stream
        lib=ct.CDLL(str(Path('libshare.so').resolve()))
        self.u,self.d=lib.shared_up,lib.shared_down
        self.u.restype=self.d.restype=None
        self.u.argtypes=[ct.c_void_p]*4+[ct.c_int,ct.c_int]
        self.d.argtypes=[ct.c_void_p,ct.c_int,ct.c_int,ct.POINTER(ct.c_void_p)]

    def prepare(self,m):
        if self.width:
            if not hasattr(m,'up_bank'):m.up_bank={}
            if self.width not in m.up_bank:
                m.up_bank[self.width]=pack(m.s13[0],self.width)
        if self.down>=0 and not hasattr(m,'down_bank'):m.down_bank=pack(m.s2[0],256)

    def parts(self,m,q,sx):
        t=len(q)
        assert t in (5,6) and q.shape==(t,5120) and q.is_contiguous() and q.dtype==torch.int8
        assert torch.npu.current_stream().npu_stream==self.stream
        if self.up<0:
            raw=n.npu_quant_matmul(q,*m.s13,output_dtype=torch.int32)
        else:
            raw=q.new_empty((t,576),dtype=torch.int32)
            self.u(self.stream,q.data_ptr(),m.up_bank[self.width].data_ptr(),raw.data_ptr(),t,self.up)
        act,scale=torch.ops._C_ascend.npu_dequant_swiglu_quant(
                x=raw,weight_scale=m.s13_fp,activation_scale=sx,
                activate_left=True,quant_mode=1,swiglu_mode=1,clamp_limit=10.)
        if self.down<0:
            y=n.npu_quant_matmul(act,*m.s2,pertoken_scale=scale,output_dtype=torch.bfloat16)
        else:
            assert act.shape==(t,288) and scale.numel()==t
            assert act.dtype==torch.int8 and scale.dtype==torch.float32
            assert m.s2[1].shape==(5120,) and m.s2[1].dtype==torch.bfloat16
            partial=q.new_empty((t,5120),dtype=torch.int32)
            y=partial.new_empty(partial.shape,dtype=torch.bfloat16)
            args=(act,m.down_bank,m.s2[1],scale,partial,y)
            assert all(z.is_contiguous() and z.device==q.device for z in args)
            self.d(self.stream,t,self.down,ptr(*args))
        return raw,act,scale,y

    def __call__(self,m,q,sx):
        return self.parts(m,q,sx)[-1]


@torch.inference_mode()
def check(stream,t):
    seed=14923+t
    gen=torch.Generator(device='npu').manual_seed(seed)
    rng=random.Random(seed)
    torch.manual_seed(seed)
    layers=40
    banks=[]
    configs=[(-1,-1)]+[(i,-1) for i in range(14)]+[(-1,j) for j in range(4)]+[(i,j) for i in (1,3,7,11) for j in (1,3)]
    ops={k:Share(stream,*k) for k in configs}
    for _ in range(layers):
        a=_w8(5120,576,'npu:0',gen)
        m=SimpleNamespace(s13=a,s13_fp=a[1].float(),s2=_w8(288,5120,'npu:0',gen))
        for op in ops.values():op.prepare(m)
        banks.append(m)
    x=torch.randn(layers,t,5120,device='npu',dtype=torch.bfloat16)
    graphs={}
    def run(op):
        return [op.parts(m,*n.npu_dynamic_quant(z)) for m,z in zip(banks,x)]
    for k,op in ops.items():
        print('testing shared',t,k,flush=True)
        run(op)
        stream.synchronize()
        g=torch.npu.NPUGraph()
        with torch.npu.graph(g,stream=stream):rows=run(op)
        graphs[k]=g,rows
    samples={k:[] for k in graphs}
    total=0
    for j in range(-4,32):
        x.normal_(std=(1.,.02,3.,12.)[j%4])
        rng.shuffle(configs)
        ev={}
        for k in configs:
            a,b=torch.npu.Event(enable_timing=True),torch.npu.Event(enable_timing=True)
            a.record()
            graphs[k][0].replay()
            b.record()
            ev[k]=a,b
        stream.synchronize()
        if j<0:continue
        for k,(a,b) in ev.items():samples[k].append(round(a.elapsed_time(b)*1000/layers,5))
        if j in (0,7,16,25,31):
            ref=[torch.stack(col) for col in zip(*graphs[-1,-1][1])]
            assert all(torch.isfinite(v).all() for v in ref)
            for k,(_,rows) in graphs.items():
                if k==(-1,-1):continue
                for i,col in enumerate(zip(*rows)):
                    v=torch.stack(col)
                    assert torch.equal(ref[i],v),(k,t,j,i,int((v!=ref[i]).sum()))
                    total+=v.numel()
            print('shared checked',t,j,len(configs)-1,total,flush=True)
    for (u,d),us in samples.items():
        print(json.dumps(dict(t=t,up=u,down=d,seed=seed,median=st.median(us),us=us)),flush=True)


if __name__=='__main__':
    import tprun
    tprun.load()
    s=torch.npu.Stream()
    s.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(s):
        for t in (6,5):check(s,t)
