"""2048 行预填充的物理缓存槽。输入为当前组 int32 原始槽和实际逻辑位置。"""
from vllm.triton_utils import triton,tl


@triton.jit
def _pack(source,positions,boundary,coords,flat,
          SHIFT:tl.constexpr,PAIR:tl.constexpr,WIDTH:tl.constexpr):
    j=tl.program_id(0)*WIDTH+tl.arange(0,WIDTH)
    raw=tl.load(source+j)
    used=raw>=0
    if PAIR:
        limit=tl.load(boundary)
        pos=tl.load(positions+j).to(tl.int32)
        used=used & (j<limit) & ((pos&1)==1) & ((raw&1)==1)
        physical=raw>>1
    else:
        physical=raw
    page=tl.where(used,physical>>SHIFT,-1)
    column=tl.where(used,physical & ((1<<SHIFT)-1),-1)
    index=tl.where(used,physical,-1)
    tl.store(coords+2*j,page)
    tl.store(coords+2*j+1,column)
    tl.store(flat+j,index.to(tl.int64))


def pack(s,p,end,xy,flat,size,compressed,width=256):
    if type(size)is not int or size<2 or size>4096 or (size&(size-1)) or width not in (128,256,512):
        raise ValueError('不支持的几何')
    _pack[(2048//width,)](s,p,end,xy,flat,SHIFT=size.bit_length()-1,PAIR=compressed,WIDTH=width)
