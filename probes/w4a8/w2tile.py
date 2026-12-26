"""W2, 36 sorted slots. Two INT4 components per activation."""
import ctypes as ct
from pathlib import Path
import torch
from w2gen import TILES


class Tile:
    def __init__(self,stream,index,policy):
        assert 0<=index<len(TILES) and policy in (0,2,8,10)
        self.lib=ct.CDLL(str(Path('libw2.so').resolve()))
        self.fn=self.lib.lx_w2_tile_launch
        self.fn.argtypes=[ct.c_void_p]*6+[ct.c_uint32]*6
        self.fn.restype=None
        self.stream=stream.npu_stream
        self.index=index
        self.policy=policy
        width,step=TILES[index]
        self.width=width if step else 0

    def __call__(self,q,tags,w,sc,tile,sched):
        assert q.shape==(36,320) and w.shape==(384,320,640)
        assert sc.shape==(384,1,5120)
        assert tags.shape==(36,) and tags.dtype==torch.int32 and q.dtype==torch.int8
        assert w.dtype==torch.int32 and sc.dtype==torch.int64
        assert all(x.device==q.device and x.is_contiguous() for x in (q,tags,w,sc))
        out=q.new_empty((72,5120),dtype=torch.float16)
        self.fn(self.stream,*(x.data_ptr() for x in (q,tags,w,sc,out)),36,320,5120,self.index,384,self.policy)
        return out
