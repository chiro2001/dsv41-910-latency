"""Execute rolling_step in one resident MIX block. Launch from the source directory."""
import ctypes as c
import json
import os
from pathlib import Path
import sys

import torch
import torch_npu


def checked_runtime():
    if not __debug__:
        raise RuntimeError("Start Python with assertions enabled")
    assert os.environ.get('TASK_QUEUE_ENABLE') == '0'
    torch.npu.set_device(0)
    assert c.CDLL('libascendcl.so').aclrtSetOpExecuteTimeOut(8) == 0
    ffts = c.c_uint64()
    size = c.c_uint32()
    fn = c.CDLL('libruntime.so').rtGetC2cCtrlAddr
    fn.argtypes = [c.POINTER(type(ffts)), c.POINTER(type(size))]
    fn.restype = c.c_int
    assert fn(c.byref(ffts), c.byref(size)) == 0 and ffts.value and size.value
    return ffts.value


@torch.inference_mode()
def run(path):
    fft = checked_runtime()
    kernel = c.CDLL(str(path.resolve())).ptodsl_launch_rolling_step
    kernel.argtypes = [c.c_uint32]+[c.c_void_p]*6+[c.c_int32]
    kernel.restype = None
    stream = torch.npu.current_stream()
    for steps in [1,2]:
        matched = 0
        for seed in range(6):
            gen = torch.Generator().manual_seed(197+seed)
            x = torch.randint(-127,128,(32,64),dtype=torch.int8,generator=gen)
            w = torch.randint(-127,128,(128,64),dtype=torch.int8,generator=gen)
            ref = torch.full((32,64),-1,dtype=torch.int32)
            for i in range(steps):
                rows = slice(16*i,16*(i+1))
                ref[rows] = x[rows].int() @ w[64*i:64*(i+1)].int().T
            buf = [x.npu(),w.npu()]+[torch.full_like(ref,-1,device='npu') for _ in range(2)]
            kernel(1,stream.npu_stream,fft,*(v.data_ptr() for v in buf),steps)
            stream.synchronize()
            for out in buf[2:]:
                y = out.cpu()
                assert torch.equal(y,ref), (seed,steps,(y!=ref).sum().item(),y[0,:4],ref[0,:4])
                ref[:steps*16] *= 2
                matched += y.numel()
        print(json.dumps(dict(rounds=steps,seeds=6,compared_including_unused=matched,errors=0)),flush=True)


if __name__ == '__main__':
    run(Path(sys.argv[1]))
