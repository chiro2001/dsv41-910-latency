"""Native and PTO signed INT4 implementations for one local TP8 W1 projection."""
import ctypes as ct
from pathlib import Path
import torch
import torch_npu as n

from narrow import Narrow
from p0 import byte_transpose
from s4gen import SHAPES


def pack(w,width):
    """Compact the nine mirrored NZ planes to [E,576/W,K/64,W,32 bytes]."""
    assert w.dtype==torch.int32 and w.shape==(384,5120,80)
    assert width in {96,144,192,288}
    raw=n.npu_format_cast(w.view(torch.int8),2)
    out=torch.empty((384,5120,72),device=w.device,dtype=torch.int32)
    for i in range(0,384,8):
        block=byte_transpose(raw[i:i+8,:,:288].contiguous())
        x=block.view(8,576//width,width,80,32).transpose(2,3).contiguous()
        out[i:i+8].view(torch.int8).copy_(x.view(8,5120,288))
    return out


class S4(Narrow):
    def __init__(self,stream,variant,policy,staged_width=0):
        super().__init__(stream,'192x2')
        assert 0<=variant<2*len(SHAPES) and policy in (0,2,4,6)
        self.tile=variant
        self.policy=policy
        self.dll=ct.CDLL(str(Path('libs4gemm.so').resolve()))
        self.fn=self.dll.lx_s4_gemm_launch
        self.fn.argtypes=self.wide.fn.argtypes
        self.fn.restype=None
        self.w2=None
        self.staged_width=staged_width
        self.width=SHAPES[variant//2][0] if variant>=2 else 0

    def __call__(self,q,tags,w,sc,tile,sched):
        if q.shape==(36,320) and self.w2 is not None:return self.w2(q,tags,w,sc,tile,sched)
        if q.shape!=(36,5120):
            return self.wide(q,tags,w,sc,tile,sched)
        # During rank replay the converted bytes occupy the front 90% of
        # the original bank, with the same base pointer through all captures.
        if self.staged_width and self.width:assert self.width==self.staged_width
        assert w.shape==(384,5120,72 if self.width and not self.staged_width else 80)
        assert sc.shape==(384,1,640)
        assert tags.shape==(36,) and tags.dtype==torch.int32 and q.dtype==torch.int8
        assert w.dtype==torch.int32 and sc.dtype==torch.int64
        assert all(x.device==q.device and x.is_contiguous() for x in (q,tags,w,sc))
        out=q.new_empty((72,576),dtype=torch.float16)
        self.fn(self.stream,*(x.data_ptr() for x in (q,tags,w,sc,out)),36,5120,640,self.tile,384,self.policy)
        return out


@torch.inference_mode()
def smoke():
    import tprun,narrow
    tprun.load()
    stream=torch.npu.current_stream()
    gen=torch.Generator(device='npu').manual_seed(358)
    w,sc,b=narrow._w4(384,5120,640,'npu:0',gen)
    weights={0:w}
    ref=Narrow(stream,'192x2')
    modes=[S4(stream,i,p) for i in range(2*len(SHAPES)) for p in (0,2,4,6)]
    checked=0
    torch.manual_seed(631)
    for hits in (1,2,3,6):
        tags=(torch.randperm(384)[:36//hits].sort().values.repeat_interleave(hits).int()*256+hits).npu()
        q=torch.randint(-128,128,(36,5120),dtype=torch.int8,device='npu')
        want=ref(q,tags,w,sc,320,2).cpu()
        assert torch.isfinite(want).all()
        for op in modes:
            if op.width not in weights:
                weights[op.width]=pack(w,op.width)
            if hits==1: print('checking',op.tile,op.policy,flush=True)
            got=op(q,tags,weights[op.width],sc,320,2).cpu()
            assert torch.equal(got,want),(op.tile,op.policy,hits,int((got!=want).sum()),got[0,:8],want[0,:8])
            checked+=got.numel()
        print('passed hits',hits,flush=True)
    print('s4 checked',len(modes),checked,flush=True)


if __name__=='__main__':
    smoke()
