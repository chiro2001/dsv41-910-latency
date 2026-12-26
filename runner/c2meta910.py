"""One-request C2 compressor replay metadata for BS1 at fixed decode width."""
from functools import wraps
import torch
import triton
import triton.language as tl

_seen=set()

@triton.jit
def _c2_fast(cu,lens,block,positions,ring,mask,src,ct,st,c,s,
             N:tl.constexpr, VALID:tl.constexpr, CS:tl.constexpr, SS:tl.constexpr, ROWS:tl.constexpr):
    i=tl.program_id(0)
    end=tl.load(cu+1).to(tl.int32)
    idx=tl.load(block).to(tl.int32)
    limit=tl.minimum(end,VALID)
    if i==0:
        first=tl.load(cu).to(tl.int32)
        size=tl.load(lens).to(tl.int32)
        used=tl.where(idx>0,tl.maximum(0,limit-first),0)
        ri=tl.arange(0,8)
        v=tl.where(ri==0,tl.maximum(0,size-(end-first)),
            tl.where(ri==1,used,tl.where(ri<4,first,tl.where(used>0,idx,0))))
        tl.store(ring+ri,v,ri<5)
        token=tl.arange(0,8)
        pos=tl.load(positions+token,token<N,other=0)
        ok=((pos&1)!=0)&(token<limit)&(idx>0)
        tl.store(mask+token,ok,token<N)
        tl.store(src+token,tl.where(ok,pos-1,0),token<N)
    if CS>0:
        a=tl.load(positions+i).to(tl.int32)
        valid=((a&1)!=0)&(i<limit)&(idx>0)
        r=tl.where(valid & (a>=1) & (a<=ROWS),a-1,0)
        col=tl.arange(0,64)
        cv=tl.load(ct+r*CS+col)
        sv=tl.load(st+r*SS+col)
        tl.store(c+i*64+col,cv)
        tl.store(s+i*64+col,sv)

def fast_runner(self,fn):
    if self._uses_a5_packed_cache or not hasattr(fn,'__code__'):
        return None
    scope={name:cell.cell_contents for name,cell in zip(fn.__code__.co_freevars,fn.__closure__ or ())}
    keys=('common','req','input_positions','ring_meta','complete_mask','source_positions',
          'full_source_cos','full_source_sin','source_cos','source_sin')
    if not all(name in scope for name in keys):return None
    comm,req,pos,ring,mask,src,ct,st,c,s=(scope[k] for k in keys)
    n=req.num_input_tokens
    if (req.num_reqs!=1 or req.num_actual_reqs!=1 or n not in (5,6)
            or req.num_actual_tokens<1 or req.num_actual_tokens>n):
        return None
    cu,lens,block=comm.query_start_loc,req.seq_lens,comm.block_table_tensor
    views=(cu,lens,block,pos,ring,mask,src)
    if (not all(isinstance(t,torch.Tensor) and t.device==ring.device for t in views)
        or ring.device.type!='npu' or cu.numel()<2 or not cu.is_contiguous()
        or pos.ndim!=1 or pos.numel()<n or pos.stride(0)!=1 or lens.numel()<1
        or block.ndim!=2 or min(block.size())<1 or ring.shape!=(5,1)
        or mask.shape!=(n,) or src.shape!=(n,) or not all(t.is_contiguous() for t in (ring,mask,src))
        or ring.dtype!=torch.int32 or src.dtype!=torch.int64 or mask.dtype!=torch.bool
        or not all(t.dtype in (torch.int32,torch.int64) for t in (cu,lens,block,pos))):
        return None
    rope=ct is not None
    if rope:
        if not all(isinstance(t,torch.Tensor) and t.device==ring.device and t.ndim==4
            and t.shape[1:]==(1,1,64) and t.stride(-1)==1 and t.dtype==torch.float32 for t in (ct,st,c,s)):
            return None
        if any(t.shape[0]!=n or not t.is_contiguous() for t in (c,s)):return None
        if ct.size(0)!=st.size(0) or ct.size(0)<n or any(
                t.stride(0)<64 or t.size(0)*t.stride(0)>=2**31 for t in (ct,st)):return None
    elif any(t is not None for t in (st,c,s)):return None
    def run():
        _seen.add((n,rope,torch.npu.is_current_stream_capturing()))
        _c2_fast[(n if rope else 1,)](cu,lens,block,pos,ring,mask,src,ct,st,c,s,n,req.num_actual_tokens,
                       ct.stride(0) if rope else 0,st.stride(0) if rope else 0,ct.size(0) if rope else 0)
    return run

def coverage():
    return sorted(set(n for n,rope,_ in _seen if rope))

def install():
    from vllm_ascend.attention.dsa_v41 import AscendDSAV41StateMetadataBuilder as B
    orig=B._publish_task

    @wraps(orig)
    def publish(self,shared,key,buffer,stage,run):
        if key=='c2:compressor' and shared.get(key) is None:
            fun=fast_runner(self,run)
            if fun is not None:run=fun
        return orig(self,shared,key,buffer,stage,run)
    B._publish_task=publish
