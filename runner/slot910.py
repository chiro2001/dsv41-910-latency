"""Assemble 2D coordinates and flat KV slots together for A3 BS1 decode."""
import os
import torch
import triton
import triton.language as tl


@triton.jit
def _slot_pair(src,pos,cu,xy,flat,size,block:tl.constexpr,
               source_stride:tl.constexpr,coord_stride:tl.constexpr,positions_stride:tl.constexpr,
               valid_rows:tl.constexpr,num_reqs:tl.constexpr,c2:tl.constexpr,use_pos:tl.constexpr):
    j=tl.arange(0,8)
    v=tl.load(src+j*source_stride,j<size,other=-1)
    good=v>=0
    if c2:
        last=tl.load(cu+num_reqs)
        good=good & ((v&1)==1) & (j<last) & (j<valid_rows)
        if use_pos:
            p=tl.load(pos+j*positions_stride,j<size,other=0)
            good=good & ((p&1)==1)
        v=v//2
    page=tl.where(good,v//block,-1)
    row=tl.where(good,v%block,-1)
    tl.store(xy+j*coord_stride,page,mask=j<size)
    tl.store(xy+j*coord_stride+1,row,mask=j<size)
    tl.store(flat+j,tl.where(good,v,-1),mask=j<size)


_lx_seen=set()


def install():
    from vllm_ascend.attention.dsa_v41 import AscendDSAV41MetadataBuilder as Builder
    orig=Builder._build_cache_slots
    verify=os.getenv('LX_SLOT_CHECK','0')=='1'
    printed=set()
    def build(self,common,req,**kw):
        n=req.num_input_tokens
        a=common.slot_mapping
        is_c2=req.cache_kind in ('long_kv','index_k') and req.compress_ratio==2
        pos=req.positions
        if (n not in (5,6) or req.is_compressor_state or self._uses_a5_packed_cache or
            req.num_reqs!=1 or req.num_actual_reqs!=1 or a is None or a.ndim!=1 or a.numel()<n or
            req.compress_ratio not in (0,1,2) or common.query_start_loc.stride(0)!=1 or
            (pos is not None and (pos.numel()<n or pos.ndim!=1))):
            return orig(self,common,req,**kw)
        k=f"slot:coordinates:c{req.compress_ratio}:b{req.storage_block_size}"
        f=f"slot:flat:c{req.compress_ratio}:b{req.storage_block_size}"
        shared=self.common_v41_metadata
        if k in shared and f in shared:
            req.slot_mapping=shared[k]
            req.flat_slot_mapping=shared[f]
            return
        xy,flat=self._packed_slot_replay_views.get((self._slot_mapping_2d,self._flat_slot_mapping),n)
        assert xy.stride(1)==1 and flat.stride(0)==1
        check=verify and not torch.npu.is_current_stream_capturing()
        if check:
            orig(self,common,req,**kw)
            xy0=xy.clone()
            flat0=flat.clone()
        _lx_seen.add(n)
        _slot_pair[(1,)](a,pos if pos is not None else a,common.query_start_loc,xy,flat,n,
                         req.storage_block_size,a.stride(0),xy.stride(0),pos.stride(0) if pos is not None else 0,
                         req.num_actual_tokens,req.num_actual_reqs,is_c2,pos is not None)
        shared[k]=req.slot_mapping=xy
        shared[f]=req.flat_slot_mapping=flat
        if check:
            assert torch.equal(xy.cpu(),xy0.cpu()) and torch.equal(flat.cpu(),flat0.cpu()),(k,xy.cpu(),xy0.cpu())
        if (k,n) not in printed:
            print('LX_SLOTS',k,n,check,flush=True)
            printed.add((k,n))
    Builder._build_cache_slots=build
