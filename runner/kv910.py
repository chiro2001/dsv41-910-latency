"""T=5/6 DSpark/DSv4.1 in-place KV writes for paged non-contiguous A3 caches.
The page stride comes from the view. A negative physical coordinate is not a write.
"""
import os
import torch
import triton
import triton.language as tl


@triton.jit
def _scatter_rows(cache, slots, x,
                  PAGE:tl.constexpr, ROW:tl.constexpr, XROW:tl.constexpr,
                  SLOT:tl.constexpr, NPAGES:tl.constexpr, BLOCK:tl.constexpr, W:tl.constexpr):
    i=tl.program_id(0)
    page=tl.load(slots+i*SLOT)
    pos=tl.load(slots+i*SLOT+1)
    if (page>=0) & (page<NPAGES) & (pos>=0) & (pos<BLOCK):
        cols=tl.arange(0,W)
        off=page.to(tl.int64)*PAGE + pos*ROW
        v=tl.load(x+i*XROW+cols)
        tl.store(cache+off+cols,v)


@triton.jit
def _scatter_flat(cache, slots, x,
                  PAGE:tl.constexpr, ROW:tl.constexpr, XROW:tl.constexpr,
                  SLOT:tl.constexpr, NPAGES:tl.constexpr, BLOCK:tl.constexpr, W:tl.constexpr):
    i=tl.program_id(0)
    s=tl.load(slots+i*SLOT)
    if (s>=0) & (s<NPAGES*BLOCK):
        cols=tl.arange(0,W)
        off=(s//BLOCK).to(tl.int64)*PAGE + s%BLOCK*ROW
        v=tl.load(x+i*XROW+cols)
        tl.store(cache+off+cols,v)


def capable(cache,slots,x):
    return (x.ndim==2 and 0<x.size(0)<=6 and x.size(1) in (128,512) and
            x.stride(1)==1 and cache.ndim==4 and cache.shape[-2:]==(1,x.size(1)) and
            cache.stride(-1)==1 and x.dtype==cache.dtype and
            x.dtype in (torch.bfloat16,torch.int8,torch.float16) and
            slots.size(0)>=x.size(0) and slots.dtype in (torch.int32,torch.int64) and
            (slots.ndim==1 or (slots.ndim==2 and slots.size(1)==2 and slots.stride(1)==1)))


def store(cache,slots,x):
    _lx_seen.add(x.shape[0])
    kernel=_scatter_flat if slots.ndim==1 else _scatter_rows
    kernel[(x.size(0),)](cache,slots,x,cache.stride(0),cache.stride(1),x.stride(0),
                         slots.stride(0),cache.size(0),cache.size(1),x.size(1))


_lx_seen=set()


def install():
    from vllm_ascend.attention import dsa_v41 as a
    from vllm_ascend.models.deepseek_v41 import dspark,indexer
    original=a.scatter_cache_sk
    reported=set()
    def write(cache,slot_mapping,values):
        possible=capable(cache,slot_mapping,values)
        if values.shape[0] in (3,5,6):
            key=(values.shape[0],values.shape[-1],possible)
            if key not in reported:
                print('LX_KV',key,tuple(cache.shape),cache.stride(),tuple(slot_mapping.shape),flush=True)
                reported.add(key)
        if possible:
            return store(cache,slot_mapping,values)
        return original(cache,slot_mapping,values)
    a.scatter_cache_sk=dspark.scatter_cache_sk=indexer.scatter_cache_sk=write
    before=dspark.DeepseekV41DSparkModel._store_standard_swa_kv
    def draft(self,shared_kv,slot_mapping,attn=None):
        if slot_mapping is not None and attn is not None and attn.packed_cache_ops is None:
            c=attn.dsa_attn.swa_cache_layer.kv_cache
            x=shared_kv.squeeze(1)
            if capable(c,slot_mapping,x):return store(c,slot_mapping,x)
        return before(self,shared_kv,slot_mapping,attn)
    dspark.DeepseekV41DSparkModel._store_standard_swa_kv=draft


@torch.inference_mode()
def validate():
    import torch_npu
    torch.npu.set_device(0)
    for dtype,w in ((torch.bfloat16,512),(torch.int8,128)):
        for flat in (True,False):
            for t in (3,5,6):
                initial=torch.randint(-95,95,(8,2,128,1,w),dtype=torch.int8).to(dtype)
                full=initial.npu()
                cpu=torch.tensor([[2,127],[6,0],[-1,-1],[4,0],[1,46],[4,101]],dtype=torch.int32)[:t].clone()
                slots=(cpu[:,0]*128+cpu[:,1]).long() if flat else cpu
                ids=slots.npu()
                vals=torch.randint(-40,40,(t,2,w),dtype=torch.int8).to(dtype)
                values=vals.npu()
                x=values[:,1,:]
                c=full[:,1]
                assert capable(c,ids,x)
                store(c,ids,x)
                torch.npu.synchronize()
                g=torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    store(c,ids,x)
                for shift in (0,1,4):
                    full.copy_(initial)
                    coord=cpu.clone()
                    coord[coord[:,0]>=0,0]=(coord[coord[:,0]>=0,0]+shift)%8
                    ids.copy_((coord[:,0]*128+coord[:,1]).long() if flat else coord)
                    vals=torch.randint(-40,40,(t,2,w),dtype=torch.int8).to(dtype)
                    values.copy_(vals)
                    g.replay()
                    torch.npu.synchronize()
                    ref=initial.clone()
                    for i,(p,q) in enumerate(coord.tolist()):
                        if p>=0:ref[p,1,q,0]=vals[i,1]
                    assert torch.equal(ref,full.cpu()),(dtype,t,shift,flat,(ref!=full.cpu()).sum())
                print('correct',dtype,w,t,flat,flush=True)

if __name__=='__main__':validate()
