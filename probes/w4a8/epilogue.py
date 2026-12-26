"""All local top-k slots must be present. Only use on TP8 local shards."""
import ctypes as c
import os
from pathlib import Path
import torch

class Restore:
    def __init__(self,stream,mode):
        assert os.environ['TASK_QUEUE_ENABLE']=='0' and mode in (0,1,2)
        self.lib=c.CDLL(str(Path('libepilogue.so').resolve()))
        self.op=self.lib.restore
        self.op.argtypes=[c.c_void_p,c.c_int,c.c_int,c.POINTER(c.c_void_p)]
        self.op.restype=None
        self.stream=stream.npu_stream
        self.mode=mode

    def __call__(self,x,bias,scales,idx,ids,scores,shared):
        t,k=ids.shape
        m=t*k
        assert (t,k,bias.size(0)) in ((6,6,384),(5,3,128))
        assert x.shape==((2*m,5120) if self.mode else (m,5120))
        assert x.dtype==(torch.float16 if self.mode else torch.bfloat16)
        assert bias.dtype==scales.dtype==scores.dtype==torch.float32
        assert bias.size(1)==5120 and shared.shape==(t,5120) and shared.dtype==torch.bfloat16
        assert idx.dtype==ids.dtype==torch.int32 and idx.numel()==m and scores.shape==ids.shape
        assert not self.mode or scales.numel()==m
        y=torch.empty_like(shared)
        args=(x,bias,scales,idx,ids,scores,shared,y)
        assert all(v.device==x.device and v.is_contiguous() for v in args)
        self.op(self.stream,t,self.mode,(c.c_void_p*8)(*(a.data_ptr() for a in args)))
        return y
