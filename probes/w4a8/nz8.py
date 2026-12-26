"""T6 W4A8 using unmodified expert NZ weights. No sorted slots or repacking."""
import ctypes as ct
import os
from pathlib import Path

import torch
import torch_npu as n
from nzcheck import load_custom, scenario, native, routing, padded_down


def pointers(*args):
    return (ct.c_void_p*len(args))(*(x.data_ptr() for x in args))


class NZ8:
    def __init__(self,stream):
        assert os.environ.get('TASK_QUEUE_ENABLE')=='0'
        lib=ct.CDLL(str(Path(os.getenv('NZ8_LIB','libnz8.so')).resolve()))
        self.stream=stream.npu_stream
        for name,count,with_mode in (('quant',4,True),('up',6,True),('act',7,False),('down',6,True)):
            fn=getattr(lib,'nz8_'+name)
            fn.argtypes=[ct.c_void_p]*count+([ct.c_int] if with_mode else [])
            fn.restype=None
            setattr(self,name,fn)
        self.end=lib.lx_end
        self.end.argtypes=[ct.c_void_p,ct.c_int,ct.POINTER(ct.c_void_p)]
        self.end.restype=None

    def run(self,up,down,x,ids,p,shared,mode):
        qmode,umode,dmode=mode
        assert qmode in range(3) and umode in range(32) and dmode in range(16)
        assert x.device.type=='npu' and x.shape==shared.shape==(6,5120) and x.dtype==shared.dtype==torch.bfloat16
        assert p.dtype==torch.float32 and ids.dtype==torch.int32 and p.shape==ids.shape==(6,6)
        assert all(v.device==x.device and v.is_contiguous() for v in (*up,*down,x,ids,p,shared))
        assert torch.npu.current_stream().npu_stream==self.stream
        for (w,sc,b),k,d in ((up,5120,576),(down,288,5120)):
            assert w.shape==(384,k,d//8) and w.dtype==torch.int32 and n.get_npu_format(w)==29
            assert sc.dtype==torch.int64 and b.dtype==torch.float32
            assert sc.numel()==b.numel()==384*d
        q=x.new_empty((6,5120),dtype=torch.int8)
        sx=x.new_empty(6,dtype=torch.float32)
        raw=x.new_empty((72,576),dtype=torch.float16)
        mid=q.new_empty((36,320))
        sm=sx.new_empty(36)
        out=raw.new_empty((72,5120))
        y=torch.empty_like(x)
        s=self.stream
        self.quant(s,x.data_ptr(),q.data_ptr(),sx.data_ptr(),qmode)
        self.up(s,*(a.data_ptr() for a in (q,ids,up[0],up[1],raw)),umode)
        self.act(s,*(a.data_ptr() for a in (raw,ids,up[2],sx,mid,sm)))
        self.down(s,*(a.data_ptr() for a in (mid,ids,down[0],down[1],out)),dmode)
        self.end(s,20,pointers(out,down[2],sm,ids,p,shared,y))
        return y,mid,sm,q,sx


def unpack(q):
    x=q.cpu().view(torch.uint8).int()
    values=torch.stack((x&15,x>>4),dim=-1).flatten(-2)
    hi,lo=((values+8)%16-8).chunk(2,-1)
    return (hi*16+lo+8).to(torch.int8)


def compare(trial,ref,x,ids,shared,tag):
    y,mid,sm,q,sx=trial
    a,b,c,_,idx=ref
    qi,order,_,scale=routing(x,ids,384)
    rows=idx.abs().cpu().long()
    assert torch.equal(order,idx)
    m=unpack(mid)
    tests=[('q',unpack(q).repeat_interleave(6,0),qi.cpu()[rows]),
           ('sx',sx.cpu().repeat_interleave(6),scale.cpu()[rows]),
           ('mid',m[:,:288],b.cpu()[rows]),('padding',m[:,288:],torch.full((36,32),8,dtype=torch.int8)),
           ('sm',sm.cpu(),c.cpu()[rows]),('y',y.cpu(),(a+shared).cpu())]
    for name,out,orig in tests:
        assert torch.isfinite(orig).all()
        if not torch.equal(out,orig):
            neq=out!=orig
            j=tuple(torch.nonzero(neq)[0].tolist())
            print('mismatch',tag,name,int(neq.sum()),float((out.float()-orig.float()).abs().max()),j,out[j].item(),orig[j].item(),flush=True)
    assert all(torch.equal(out,orig) for _,out,orig in tests)
    return sum(out.numel() for _,out,_ in tests)


@torch.inference_mode()
def validate(stream):
    op=NZ8(stream)
    inputs=scenario(6,384,6,18728)
    up,down,x,ids,p=inputs
    shared=torch.randn_like(x)
    ref=native(up,padded_down(down),x,ids,p)
    stream.synchronize()
    print('reference',float(ref[0].float().norm()),flush=True)
    count=0
    for k in range(32):
        mode=(k%3,k,k%16)
        trial=op.run(*inputs,shared,mode)
        stream.synchronize()
        count+=compare(trial,ref,x,ids,shared,mode)
        if k in (0,7,15,23,31):print('nz8 checked',k,count,flush=True)


if __name__=='__main__':
    torch.npu.set_device(0)
    torch.npu.config.allow_internal_format=True
    load_custom()
    stream=torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):validate(stream)
