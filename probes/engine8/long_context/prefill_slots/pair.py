"""2048 行的双请求压缩环形控制量和源位置。实际边界在设备上读取。"""

def _pair_kernel(qsl,seq_lens,position,blocks,ring,complete,source,qstep,sstep,pstep,bstep):
    pid = tl.program_id(0)
    index = pid*128 + tl.arange(0,128)
    boundary = tl.load(qsl+qstep).to(tl.int32)
    raw_end = tl.load(qsl+2*qstep)
    block0 = tl.load(blocks)
    block1 = tl.load(blocks+bstep)
    ok0 = block0>0
    ok1 = block1>0
    if pid == 0:
        start = tl.load(qsl).to(tl.int32)
        end = raw_end.to(tl.int32)
        len0 = tl.load(seq_lens)
        len1 = tl.load(seq_lens+sstep)
        used0 = tl.where(ok0,tl.maximum(tl.minimum(boundary,2048)-start,0),0)
        used1 = tl.where(ok1,tl.maximum(tl.minimum(end,2048)-boundary,0),0)
        # 视图为 (5,2)，按字段存两列。历史长度和起点即使无有效块也必须保留。
        tl.store(ring,tl.maximum(len0-(boundary-start),0).to(tl.int32))
        tl.store(ring+1,tl.maximum(len1-(end-boundary),0).to(tl.int32))
        tl.store(ring+2,used0)
        tl.store(ring+3,used1)
        tl.store(ring+4,start)
        tl.store(ring+5,boundary)
        tl.store(ring+6,start)
        tl.store(ring+7,boundary)
        tl.store(ring+8,tl.where(used0>0,block0,0).to(tl.int32))
        tl.store(ring+9,tl.where(used1>0,block1,0).to(tl.int32))
    # searchsorted(ends.int(), index, right=True).clamp_max(1) 在边界处选第二行。
    has_ring = ((index<boundary) & ok0) | ((index>=boundary) & ok1)
    pos = tl.load(position+index*pstep)
    take = ((pos.to(tl.int32)&1)==1) & (index<tl.minimum(raw_end,2048)) & has_ring
    tl.store(complete+index,take)
    tl.store(source+index,tl.where(take,pos-1,0))


def load_pair():
    global tl
    from vllm.triton_utils import triton,tl
    return triton.jit(_pair_kernel)[(16,)]
