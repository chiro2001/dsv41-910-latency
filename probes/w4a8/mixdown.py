"""Single-launch TP8 T6 native INT4 projection + AIV output reconstruction."""
from pathlib import Path
import os
import ctypes as c
import torch
from mix import ptr


class Down:
    def __init__(self,stream,mode):
        assert os.environ['TASK_QUEUE_ENABLE']=='0' and mode in (0,1,2)
        self.mode=mode
        self.stream=stream.npu_stream
        self.lib=c.CDLL(str(Path(os.environ.get('DOWN_LIB','../pypto910/libmixdown.so')).resolve()))
        self.call=self.lib.mix_down
        self.call.argtypes=[c.c_void_p,c.c_int,c.POINTER(c.c_void_p)]
        self.call.restype=None

    def __call__(self,mid,tags,wb,sm,idx,labels,scores,shared):
        w,sc,bias=wb
        assert mid.shape==(36,320) and w.shape==(384,320,640) and sc.shape==(384,1,5120)
        assert mid.dtype==torch.int8 and w.dtype==torch.int32 and sc.dtype==torch.int64
        assert tags.shape==sm.shape==idx.shape==(36,) and bias.shape==(384,5120)
        assert tags.dtype==idx.dtype==labels.dtype==torch.int32 and labels.shape==scores.shape==(6,6)
        assert sm.dtype==scores.dtype==bias.dtype==torch.float32
        assert shared.shape==(6,5120) and shared.dtype==torch.bfloat16
        raw=mid.new_empty((72,5120),dtype=torch.float16)
        y=torch.empty_like(shared)
        args=(mid,tags,w,sc,raw,bias,sm,idx,labels,scores,shared,y)
        assert all(x.is_contiguous() and x.device==mid.device for x in args)
        self.call(self.stream,self.mode,ptr(*args))
        return raw,y


@torch.inference_mode()
def smoke():
    import tprun
    from epilogue import Restore
    from slot_gemm import SlotGemm
    tprun.load()
    torch.manual_seed(1982)
    stream=torch.npu.current_stream()
    base=SlotGemm(stream,'12')
    restore=Restore(stream,2)
    modes=[Down(stream,mode) for mode in range(3)]
    wb=tprun._w4(384,320,5120,'npu:0',torch.Generator(device='npu:0').manual_seed(253))
    count=0
    for rep in range(3):
        for hits in [1,2,3,6]:
            ids=torch.randperm(384)[:36//hits].repeat_interleave(hits).int()[torch.randperm(36)]
            sorted_ids,order=torch.sort(ids,stable=True)
            idx=order.argsort().int().npu()
            labels=ids.reshape(6,6).npu()
            tags=(sorted_ids*256+hits).npu()
            mid=torch.randint(-128,128,(36,320),dtype=torch.int8,device='npu')
            sm=torch.rand(36,device='npu')*.02
            scores=torch.rand(6,6,device='npu')
            shared=torch.randn(6,5120,dtype=torch.bfloat16,device='npu')
            raw=base(mid,tags,*wb[:2],1024,4)
            ref=restore(raw,wb[2],sm,idx,labels,scores,shared)
            expected=(raw.cpu(),ref.cpu())
            assert all(torch.isfinite(z).all() for z in expected)
            for op in modes:
                values=op(mid,tags,wb,sm,idx,labels,scores,shared)
                stream.synchronize()
                for i,(x,y) in enumerate(zip(values,expected)):
                    x=x.cpu()
                    assert torch.equal(x,y),(rep,hits,op.mode,i,int((x!=y).sum()))
                    count+=y.numel()
    print('mixdown checked',len(modes),count,flush=True)


if __name__=='__main__':
    smoke()
