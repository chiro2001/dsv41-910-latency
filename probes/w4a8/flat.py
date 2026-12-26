"""Local T6, K6 FFN with one split per token, routed in original Top-K order."""
import ctypes as ct
from pathlib import Path
import torch
import torch_npu
from mix import ptr
from s4mm import S4
from w2tile import Tile


class Flat(S4):
    def __init__(self,stream,variant,policy):
        super().__init__(stream,13,2,144)
        self.down=Tile(stream,variant,policy)
        self.resident=None
        self.token_down=None
        assert policy in (0,2)
        lib=self.lib=ct.CDLL(str(Path('libflat.so').resolve()))
        for fn in (lib.lx_flat_up_launch,lib.lx_flat_down_launch):
            fn.argtypes=self.fn.argtypes
            fn.restype=None
        lib.launch_flat_act.argtypes=self.mid.argtypes
        lib.launch_flat_act.restype=None
        lib.launch_flat.argtypes=[ct.c_void_p,ct.c_int,ct.c_int,ct.POINTER(ct.c_void_p)]
        lib.launch_flat.restype=None
        self.idx=torch.arange(36,device='npu',dtype=torch.int32)

    def gate(self,g,x,r,pre,post,comb):
        assert g.n==6 and g.width==384
        q=x.new_empty((6,5120),dtype=torch.int8)
        sx=x.new_empty(6,dtype=torch.float32)
        self.lib.launch_flat(self.stream,6,384,ptr(x,r,pre,post,comb,*g.w,*g.out,g.tmp,g.p,g.logits,q,sx))
        return (*g.out,g.logits),q,sx

    def __call__(self,q,tags,w,sc,tile,sched):
        if q.shape[0]==15:
            return self.wide(q,tags,w,sc,tile,sched)
        up=q.shape==(6,5120)
        if not up and self.token_down is not None:return self.token_down(q,tags,w,sc)
        if up and self.resident is not None:return self.resident(q,tags,w,sc)
        k,n,v,s=(5120,640,13,2) if up else (320,5120,self.down.index,self.down.policy)
        assert up or q.shape==(36,320)
        assert tags.shape==(36,) and tags.dtype==torch.int32
        assert w.shape==(384,k,n//8) or (up and w.shape==(384,5120,72))
        assert sc.shape==(384,1,n)
        assert q.dtype==torch.int8 and w.dtype==torch.int32 and sc.dtype==torch.int64
        assert all(x.device==q.device and x.is_contiguous() for x in (q,tags,w,sc))
        out=q.new_empty((72,576 if up else n),dtype=torch.float16)
        fn=self.lib.lx_flat_up_launch if up else self.lib.lx_flat_down_launch
        fn(self.stream,*(x.data_ptr() for x in (q,tags,w,sc,out)),36,k,n,v,384,s)
        return out

    def merge(self,raw,tags,bias,sx,up):
        if not up or tags.numel()!=36:
            return self.vec(raw,tags,bias,sx,up)
        assert raw.shape==(72,576) and bias.shape==(384,640) and sx.shape==(6,)
        assert raw.dtype==torch.float16 and bias.dtype==sx.dtype==torch.float32
        out=raw.new_empty((36,320),dtype=torch.int8)
        ts=sx.new_empty(36)
        self.lib.launch_flat_act(self.stream,*(v.data_ptr() for v in (raw,tags,bias,sx,out,ts)),576,384,36,2)
        return out,ts


@torch.inference_mode()
def check():
    import tprun,narrow
    from gate8 import BoundGate
    from mix import rand,m
    from s4mm import pack
    from epilogue import Restore
    from moe.a3_adapter import load_kernels
    torch.manual_seed(2057)
    tprun.load()
    load_kernels()
    stream=torch.npu.current_stream()
    gate=BoundGate(stream,m.make_dummy_weights('npu:0',1993),
                   (torch.randn(384,5120)/5120**.5).bfloat16().npu().T,6)
    wa,wb=narrow.weights(384,torch.Generator(device='npu').manual_seed(656))
    w=pack(wa[0],144)
    ref=S4(stream,13,2)
    fused=[Flat(stream,i,0) for i in (0,1,2)]
    restore=Restore(stream,2)
    cases=0
    for hits in (1,2,3,6):
        # Each token contains six distinct experts. Vary the order within each row.
        labels=torch.randperm(384)[:36//hits].reshape(-1,6).repeat(hits,1)
        labels=torch.stack([x[torch.randperm(6)] for x in labels]).int().npu()
        inp=(rand(6,5120),rand(6,4,5120),torch.rand(6,4).npu(),torch.rand(6,4).npu(),torch.rand(6,4,4).softmax(-1).npu())
        expected=[x.cpu() for x in gate(*inp)]
        scores=torch.rand(6,6).npu()
        shared=rand(6,5120)
        b,idx,tags,sx=torch.ops.lx_a3_moe.dispatch(gate.out[1],labels,0,384,True)
        raw=ref(b,tags,w,wa[1],320,2)
        mid,sm=ref.merge(raw,tags,wa[2],sx.view(-1),True)
        z=ref(mid,tags,*wb[:2],1024,4)
        y=restore(z,wb[2],sm,idx,labels,scores,shared)
        def unsort(v):
            return v.cpu().view(36,-1)[idx.cpu().long()]
        want=expected+[unsort(v) for v in (b,sx,raw,mid,sm,z)]+[y.cpu()]
        for op in fused:
            ff,bits,sc=op.gate(gate,*inp)
            # Use the compact bank in this standalone test.
            tag=labels.view(-1)
            a=op(bits,tag,w,wa[1],320,2)
            v,q=op.merge(a,tag,wa[2],sc,True)
            d=op(v,tag,*wb[:2],1024,4)
            result=restore(d,wb[2],q,op.idx,labels,scores,shared)
            got=[x.cpu() for x in ff]+[x.cpu().repeat_interleave(6,0).view(36,-1) for x in (bits,sc)]
            got+=[x.cpu().view(36,-1) for x in (a,v,q,d)]+[result.cpu()]
            for j,(x,r) in enumerate(zip(got,want,strict=True)):
                assert torch.isfinite(x).all() and torch.equal(x,r),(hits,op.down.index,j,int((x!=r).sum()))
                cases+=x.numel()
    print('flat checked',len(fused),cases,flush=True)


if __name__=='__main__':
    check()
