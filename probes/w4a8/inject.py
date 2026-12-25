"""Only for controlled graph probes with TASK_QUEUE_ENABLE=0. Preallocate before capture."""
import ctypes as c
from pathlib import Path
import torch
import os

class Inline:
    def __init__(self,stream,weights,q,sx,ids,idx):
        assert os.environ.get('TASK_QUEUE_ENABLE')=='0'
        rt=c.CDLL("libascendcl.so")
        assert rt.aclrtSetOpExecuteTimeOut(8)==0
        p=c.c_void_p
        self.kernel=c.CDLL(str(Path('libinline.so').resolve())).lx_both_launch
        self.kernel.argtypes=[p,c.POINTER(p),c.c_int,c.c_int]
        self.kernel.restype=None
        self.stream=stream.npu_stream
        layers,self.m,h=q.shape
        self.e=weights[0][0][0].shape[0]
        assert h==5120 and self.m<=36 and self.e<=96
        self.work=[torch.empty((layers,*shape),device='npu',dtype=d) for d,shape in [
            (torch.int8,(self.m,h)),(torch.int32,(self.m,)),(torch.float16,(2*self.m,h)),
            (torch.float32,(self.m,)),(torch.int8,(self.m,2304)),(torch.bfloat16,(self.m,h))]]
        self.ptr=[]
        for j in range(layers):
            a,b=weights[j%len(weights)]
            args=q[j],sx[j],ids[j],idx,*a,*b,*(w[j] for w in self.work)
            self.ptr.append((p*16)(*(z.data_ptr() for z in args)))
    def __call__(self,j):
        self.kernel(self.stream,self.ptr[j],self.m,self.e)
        return self.work[-1][j]
