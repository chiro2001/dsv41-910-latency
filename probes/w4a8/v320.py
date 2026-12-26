"""Raw launches only with TASK_QUEUE_ENABLE=0 inside the resident stream."""
import ctypes as c
from pathlib import Path
import torch

class Vector:
    def __init__(self,stream,stage):
        self.lib=c.CDLL(str(Path('libv320.so').resolve()))
        self.run=self.lib.launch_vec
        self.run.argtypes=[c.c_void_p]*7+[c.c_int]*4
        self.run.restype=None
        self.stream=stream.npu_stream
        self.stage=stage
        self.pitch=8 if stage&1 else 1
    def __call__(self,raw,tags,bias,scales,up):
        n=640 if up else 5120
        m=tags.numel()
        e=bias.shape[0]
        assert raw.shape==(m*2,n) and bias.shape==(e,n)
        assert (m,e) in ((36,384),(15,128)) and self.stage in range(4)
        assert scales.numel()==(m if up else m*self.pitch)
        assert raw.dtype==torch.float16 and tags.dtype==torch.int32 and bias.dtype==scales.dtype==torch.float32
        out=raw.new_empty((m,320 if up else 5120),dtype=torch.int8 if up else torch.bfloat16)
        ts=scales.new_empty(m*self.pitch) if up else scales
        self.run(self.stream,*(x.data_ptr() for x in (raw,tags,bias,scales,out,ts)),n,e,m,self.stage)
        return out,ts
