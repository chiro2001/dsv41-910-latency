"""TP8 target only. Digits select grouped, per-slot or run leader scheduling."""
import ctypes as c
from pathlib import Path
import torch


class SlotGemm:
    def __init__(self, stream, policies):
        self.library = c.CDLL(str(Path('libslots.so').resolve()))
        self.fn = self.library.lx_slots_gemm_launch
        self.fn.argtypes = [c.c_void_p]*6 + [c.c_uint32]*6
        self.fn.restype = None
        self.stream = stream.npu_stream
        self.policies = tuple(map(int,policies))
        assert len(self.policies) == 2 and all(0 <= x <= 2 for x in self.policies)

    def __call__(self, q, tags, w, sc, tile, sched):
        m,k = q.shape
        which = self.policies[int(k!=5120)]
        if not which or m==15:
            return torch.ops.lx_a3_stream.gemm(q,tags,w,sc,tile,sched)
        e,kw,n8 = w.shape
        n = n8*8
        assert m==36 and e==384 and kw==k and (k,n,tile) in [(5120,640,320),(320,5120,1024)]
        assert tags.shape==(m,) and tags.dtype==torch.int32 and sc.shape==(e,1,n)
        assert q.dtype==torch.int8 and w.dtype==torch.int32 and sc.dtype==torch.int64
        assert all(a.device==q.device and a.is_contiguous() for a in (q,tags,w,sc))
        out = q.new_empty((2*m,n),dtype=torch.float16)
        self.fn(self.stream,*(a.data_ptr() for a in (q,tags,w,sc,out)),m,k,n,tile,e,sched+8*(which==2))
        return out
