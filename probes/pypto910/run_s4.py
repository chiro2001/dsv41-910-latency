"""A3 hardware check. The launch API receives exactly the same bytes for S8 and S4."""
import ctypes as ct
import json
import os
from pathlib import Path

import torch
import torch_npu


def packed(x):
    assert x.dtype==torch.int32 and -8<=x.min() and x.max()<=7
    return ((x[:,::2]&15) | ((x[:,1::2]&15)<<4)).to(torch.int8).contiguous()


def launch(name):
    lib=ct.CDLL(str(Path('s4build/a3',name).resolve()))
    fn=lib.ptodsl_launch_s4_probe
    fn.argtypes=[ct.c_uint32]+[ct.c_void_p]*4
    fn.restype=None
    return fn


@torch.inference_mode()
def check():
    if not __debug__ or os.environ.get('TASK_QUEUE_ENABLE')!='0':
        raise RuntimeError('Enable assertions and use TASK_QUEUE_ENABLE=0')
    torch.npu.set_device(0)
    assert ct.CDLL('libascendcl.so').aclrtSetOpExecuteTimeOut(8)==0
    stream=torch.npu.current_stream()
    variants=[launch('libstock.so'),launch('libs4.so')]
    compared=diff=0
    for seed in range(20):
        g=torch.Generator().manual_seed(1931+seed)
        q=torch.randint(-128,128,(8,512),dtype=torch.int32,generator=g)
        w=torch.randint(-8,8,(192,512),dtype=torch.int32,generator=g)
        q[0]=torch.arange(-128,128,dtype=torch.int32).repeat(2)
        if seed==0:
            w[:,::2]=0
        elif seed==1:
            w[:,1::2]=0
        elif seed==2:
            w.fill_(-8)
            q[1].fill_(-128)
        elif seed==3:
            w.fill_(7)
            q[1].fill_(127)
        split=torch.stack((q//16,(q&15)-8),dim=1).reshape(16,512)
        a,b=packed(split),packed(w)
        x,y=a.npu(),b.npu()
        expected=[a.int()@b.int().T,split@w.T]
        out=[]
        for op,ref in zip(variants,expected):
            z=torch.full((16,192),-99999999,dtype=torch.int32,device='npu')
            op(1,stream.npu_stream,x.data_ptr(),y.data_ptr(),z.data_ptr())
            stream.synchronize()
            got=z.cpu()
            assert torch.equal(got,ref),(seed,int((got!=ref).sum()),got[0,:4],ref[0,:4])
            out.append(got)
        diff+=int((out[0]!=out[1]).sum())
        restored=16*out[1][::2]+out[1][1::2]+8*w.sum(1,dtype=torch.int32)
        assert torch.equal(restored,q@w.T)
        compared+=restored.numel()
    assert diff>0
    print(json.dumps(dict(target='a3',cases=20,m=16,n=192,k_s4=512,k_s8=256,
                          s8_checked=2*compared,s4_checked=2*compared,w4a8_checked=compared,
                          s8_s4_differences=diff,errors=0)),flush=True)


if __name__=='__main__':
    check()
