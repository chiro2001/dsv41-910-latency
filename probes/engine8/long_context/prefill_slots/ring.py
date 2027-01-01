"""单会话 2048 行二倍压缩的元数据内核。调用方保证固定视图与输入类型。"""

def _ring_kernel(qsl,seq_lens,position,blocks,ring,complete,source):
    pid = tl.program_id(0)
    index = pid*128 + tl.arange(0,128)
    raw_end = tl.load(qsl+1)
    bound = tl.minimum(raw_end,2048)
    first = tl.load(blocks)
    live = first > 0
    if pid == 0:
        end = raw_end.to(tl.int32)
        start = tl.load(qsl).to(tl.int32)
        length = tl.load(seq_lens).to(tl.int32)
        used = tl.where(live,tl.maximum(tl.minimum(end,2048)-start,0),0)
        tl.store(ring,tl.maximum(length-(end-start),0))
        tl.store(ring+1,used)
        tl.store(ring+2,start)
        tl.store(ring+3,start)
        tl.store(ring+4,tl.where(used>0,first,0).to(tl.int32))
    # 真实 B1 的 searchsorted(..., right=True) 经 clamp_max(0) 后恒为零。
    # 位置保留 int64，取奇偶只需最低位。物理 PAD 仍写零。
    pos = tl.load(position+index)
    take = ((pos.to(tl.int32)&1)==1) & (index<bound) & live
    tl.store(complete+index,take)
    tl.store(source+index,tl.where(take,pos-1,0))


def load_kernel():
    global tl
    from vllm.triton_utils import triton,tl
    return triton.jit(_ring_kernel)[(16,)]
