"""Skip the tenth NZ plane in the TP8 target up projection."""
import ctypes as c
import os
from pathlib import Path
import torch
import torch_npu as n
import tprun
from slot_gemm import SlotGemm
from v320 import Vector

# Mirror the last 32 up channels into the 32 padded gate channels. Their
# paired up channels remain identically zero. The stock graph can consume
# this storage too, with no effect on the effective SwiGLU result.
needle = '            w[:,:,288:320].zero_()'
assert tprun.src.count(needle)==1
exec(tprun.src.replace(needle,'''            w[:,:,288:320].copy_(w[:,:,576:608].clone())
            s[sl,288:320].copy_(s[sl,576:608].clone())'''))


def weights(e,gen):
    if e==128:
        return tprun.weights(e,gen)
    assert e==384
    return _w4(e,5120,640,gen.device,gen),tprun._w4(e,320,5120,gen.device,gen)


def convert_up(up):
    """Repack an existing zero-padded NZ W1 bank outside graph capture."""
    w,sc,bias=up
    assert w.dtype==torch.int32 and w.shape==(384,5120,80)
    assert sc.dtype==torch.int64 and sc.shape==(384,1,640)
    assert bias.dtype==torch.float32 and bias.shape==(384,640)
    raw=n.npu_format_cast(w.view(torch.int8),2)
    assert raw.shape==(384,5120,320)
    # Each byte contains two adjacent signed 4-bit channels.
    for start in (288,608):
        assert not raw[:,:,start//2:start//2+16].contiguous().bool().any().item()
        assert not bias[:,start:start+32].contiguous().bool().any().item()
    raw[:,:,144:160].copy_(raw[:,:,288:304].clone())
    new=n.npu_format_cast(raw,29).view(torch.int32).contiguous()
    sc2,b2=sc.clone(),bias.clone()
    sc2[:,:,288:320].copy_(sc[:,:,576:608])
    b2[:,288:320].copy_(bias[:,576:608])
    return new,sc2,b2


class Narrow:
    def __init__(self, stream, layout):
        assert os.environ['TASK_QUEUE_ENABLE']=='0'
        self.wide=SlotGemm(stream,'12')
        self.vec=Vector(stream,2)
        self.library=c.CDLL(str(Path('libnarrow.so').resolve()))
        self.fn=self.library.lx_narrow_gemm_launch
        self.fn.argtypes=self.wide.fn.argtypes
        self.fn.restype=None
        self.mid=self.library.launch_narrow
        self.mid.argtypes=self.vec.run.argtypes
        self.mid.restype=None
        self.stream=stream.npu_stream
        self.tile,self.policy=map(int,layout.split('x'))
        assert self.tile in (320,192) and self.policy in (0,2,4,6,8,10,12,14)

    def __call__(self,q,tags,w,sc,tile,sched):
        if q.shape!=(36,5120):
            return self.wide(q,tags,w,sc,tile,sched)
        assert w.shape==(384,5120,80) and sc.shape==(384,1,640)
        assert q.dtype==torch.int8 and w.dtype==torch.int32 and sc.dtype==torch.int64
        assert tags.shape==(36,) and tags.dtype==torch.int32
        assert all(x.device==q.device and x.is_contiguous() for x in (q,tags,w,sc))
        out=q.new_empty((72,576),dtype=torch.float16)
        self.fn(self.stream,*(x.data_ptr() for x in (q,tags,w,sc,out)),36,5120,640,self.tile,384,self.policy)
        return out

    def merge(self,raw,tags,bias,sx,up):
        if not up or tags.numel()!=36:
            return self.vec(raw,tags,bias,sx,up)
        assert raw.shape==(72,576) and bias.shape==(384,640) and sx.shape==(36,)
        assert raw.dtype==torch.float16 and bias.dtype==sx.dtype==torch.float32
        out=raw.new_empty((36,320),dtype=torch.int8)
        ts=sx.new_empty(36)
        self.mid(self.stream,*(v.data_ptr() for v in (raw,tags,bias,sx,out,ts)),576,384,36,2)
        return out,ts


@torch.inference_mode()
def sanity():
    tprun.load()
    stream=torch.npu.current_stream()
    def gen():
        return torch.Generator(device='npu:0').manual_seed(527)
    w0=tprun._w4(384,5120,640,'npu:0',gen())
    w1=_w4(384,5120,640,'npu:0',gen())
    reference=Vector(stream,2)
    policies=[str(w)+'x'+str(p) for w in (320,192) for p in (0,2,4,6,8,10,12,14)]
    candidates=[Narrow(stream,p) for p in policies]
    torch.manual_seed(1312)
    checked=0
    for hits in (1,2,3,6):
        q=torch.randint(-128,128,(36,5120),dtype=torch.int8,device='npu')
        ids=torch.randperm(384)[:36//hits].sort().values.repeat_interleave(hits).int()
        tags=(ids*256+hits).npu()
        sx=torch.rand(36,device='npu')*.02+.001
        def base(w):
            raw=torch.ops.lx_a3_stream.gemm(q,tags,*w[:2],320,2)
            bits,scale=reference(raw,tags,w[2],sx,True)
            return raw.cpu(),bits.cpu(),scale.cpu()
        raw,bits,sc=base(w0)
        assert torch.isfinite(raw).all() and torch.isfinite(sc).all()
        _,b,s=base(w1)
        assert torch.equal(b,bits) and torch.equal(s,sc)
        expected=raw[:,:576].clone()
        expected[:,288:320]=raw[:,576:608]
        for op in candidates:
            x=op(q,tags,*w1[:2],320,2)
            b,s=op.merge(x,tags,w1[2],sx,True)
            for j,(a,y) in enumerate([(x,expected),(b,bits),(s,sc)]):
                z=a.cpu()
                assert torch.equal(z,y),(hits,op.tile,op.policy,j,(z!=y).sum().item())
                checked+=z.numel()
    print('narrow checked',len(candidates),checked,flush=True)


if __name__=='__main__':
    sanity()
