"""One MIX entry through Q re-quantization and short paged KV updates."""
import ctypes as c
from pathlib import Path
import os
import torch
import qkv
from chain import launch
from mix import ptr


class Front:
    def __init__(self, family):
        assert family in ('pto','asc') and os.environ.get('TASK_QUEUE_ENABLE')=='0'
        lib=c.CDLL(str(Path(os.environ.get('FRONT_LIB','../pypto910/libfront.so')).resolve()))
        self.run=getattr(lib,family+'_front')
        self.run.argtypes=launch.argtypes
        self.run.restype=None

    def __call__(self,stream,t,cur,qg,kg,cos,sin,cache,xy):
        assert t in (5,6) and len(cur)==21
        assert cache.shape==(512,512) and cache.dtype==qg.dtype==kg.dtype==torch.bfloat16
        assert xy.shape==(t,2) and xy.dtype==torch.int32
        assert qg.shape==(1280,) and kg.shape==(512,)
        assert cos.dtype==sin.dtype==torch.float32 and cos.shape==sin.shape==(t,1,1,64)
        assert qkv._lut.numel()==128 and qkv._lut.dtype==torch.int32
        qi=cache.new_empty((t,1280),dtype=torch.int8)
        qs=cache.new_empty(t,dtype=torch.float32)
        extra=(qg,kg,cos,sin,qkv._lut,cache,xy,qi,qs)
        assert all(v.device==cache.device and v.is_contiguous() for v in extra)
        args=(c.c_void_p*30)(*cur,*ptr(*extra))
        self.run(stream,t,1,7,args)
        return qi,qs
