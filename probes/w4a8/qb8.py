"""A3 one TP8 rank, BS=1. Q_B with quantized input, per-token and per-channel scales."""
import ctypes as ct
import os
from pathlib import Path
import torch
import torch_npu as n
import qkv


pack=qkv.pack_query


class Project:
    def __init__(self,stream,mode):
        assert os.environ['TASK_QUEUE_ENABLE']=='0' and 0<=mode<12
        self.fn=ct.CDLL(str(Path('libqb8.so').resolve())).qb8
        self.fn.argtypes=[ct.c_void_p]+[ct.c_int]*4+[ct.POINTER(ct.c_void_p)]
        self.fn.restype=None
        self.mode=mode
        self.parts=3 if mode<6 else 2
        self.stream=stream.npu_stream
        qkv.initialize()

    def __call__(self,qi,qs,w,rope):
        packed,ws=w
        cos,sin=rope[:2]
        t=qi.size(0)
        assert t in (5,6) and qi.shape==(t,1280) and qs.numel()==t
        assert qi.dtype==packed.dtype==torch.int8 and qs.dtype==torch.float32
        assert all(x.device==qi.device and x.is_contiguous() for x in (qi,qs,packed,ws))
        assert all(x.dtype==torch.float32 and x.device==qi.device and x.numel()==t*64
                   and x.shape[0]==t and x.stride(-1)==1 for x in (cos,sin))
        raw=qi.new_empty((t,4096),dtype=torch.int32)
        y=qi.new_empty((t,8,512),dtype=torch.bfloat16)
        args=(qi,packed,ws,qs,cos,sin,qkv._lut,raw,y)
        self.fn(self.stream,t,cos.stride(0),sin.stride(0),self.mode,
                (ct.c_void_p*len(args))(*(x.data_ptr() for x in args)))
        return y


@torch.inference_mode()
def test(t,stream,layers=40):
    import json, random, statistics as st
    seed=858+t
    gen=torch.Generator(device='npu').manual_seed(seed)
    def signed(*shape):
        return torch.randint(-128,128,shape,dtype=torch.int8,device='npu',generator=gen)
    def rand(*shape):
        return torch.rand(shape,device='npu',generator=gen)
    ops=[Project(stream,i) for i in range(12)]
    refs=[]
    banks={p:[] for p in (2,3)}
    for _ in range(layers):
        w=signed(1280,4096)
        ws=(rand(4096)*.002+.0002).bfloat16()
        refs.append((n.npu_format_cast(w,29),ws))
        for p in banks:banks[p].append(pack(refs[-1],p))
    x=signed(layers,t,1280)
    scale=rand(layers,t)*.05
    theta=rand(t,32).repeat_interleave(2,dim=1).view(t,1,1,64)*6
    rope=(theta.cos(),theta.sin())
    def run(i):
        out=[]
        for j in range(layers):
            if i<0:
                y=n.npu_quant_matmul(x[j],*refs[j],pertoken_scale=scale[j],output_dtype=torch.bfloat16)
                torch.ops._C_ascend.inplace_partial_rotary_mul(
                    y.view(t,1,8,512),*rope,"interleave",[448,512])
                out.append(y.view(t,8,512))
            else:out.append(ops[i](x[j],scale[j],banks[ops[i].parts][j],rope))
        return out
    graphs={}
    for i in range(-1,len(ops)):
        print('checking',t,i,flush=True)
        run(i)
        stream.synchronize()
        graph=torch.npu.NPUGraph()
        with torch.npu.graph(graph,stream=stream): out=run(i)
        graphs[i]=(graph,out)
        graph.replay()
        stream.synchronize()
        actual=torch.stack(out).cpu()
        if i==-1:want=actual
        if not torch.equal(actual,want):
            rows=torch.nonzero(actual!=want)
            z=tuple(rows[0].tolist())
            print('mismatch',i,len(rows),z,actual[z],want[z],int((rows[:,-1]>=448).sum()),flush=True)
            raise AssertionError('mismatch')
    rng=random.Random(seed)
    order=list(graphs)
    stats={i:[] for i in order}
    for j in range(-4,32):
        x.copy_(signed(*x.shape))
        scale.copy_(rand(layers,t)*.06)
        phase=rand(t,32).repeat_interleave(2,dim=1).view(t,1,1,64)*9
        rope[0].copy_(phase.cos())
        rope[1].copy_(phase.sin())
        rng.shuffle(order)
        events={}
        for i in order:
            a,b=torch.npu.Event(enable_timing=True),torch.npu.Event(enable_timing=True)
            a.record()
            for rep in range(3):graphs[i][0].replay()
            b.record()
            events[i]=a,b
        stream.synchronize()
        if j>=0:
            for i,(a,b) in events.items():stats[i].append(round(a.elapsed_time(b)*1000/(3*layers),5))
        if j in (0,8,16,24,31):
            ref=torch.stack(graphs[-1][1]).cpu()
            assert torch.isfinite(ref).all()
            for i in range(len(ops)):
                got=torch.stack(graphs[i][1]).cpu()
                assert torch.equal(got,ref),(j,i,int((ref!=got).sum()))
            print('qb8 checked',t,j,len(ops),ref.numel(),flush=True)
    for i,us in stats.items():
        print(json.dumps(dict(t=t,mode=i,seed=seed,layers=layers,median=st.median(us),us=us)),flush=True)


if __name__=='__main__':
    import tprun
    tprun.load()
    stream=torch.npu.Stream()
    with torch.npu.stream(stream):
        for t in (6,5):test(t,stream)
