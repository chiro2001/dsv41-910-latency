"""Packed W8A8 QA+KV epilogue on 910. Guard all paged writes including graph padding."""
import torch
import torch_npu
import triton
import triton.language as tl
from triton.language.extra.cann.extension import extract_slice, insert_slice


@triton.jit
def _split_scatter(ab,q_gain,k_gain,c,s,cache,xy,out,scale,
                   ab_s:tl.constexpr,c_s:tl.constexpr,s_s:tl.constexpr,
                   p_s:tl.constexpr,r_s:tl.constexpr,xy_s:tl.constexpr,
                   npage:tl.constexpr,block:tl.constexpr,quant:tl.constexpr):
    row=tl.program_id(0)
    j=tl.arange(0,2048)
    a=tl.load(ab+row*ab_s+j,j<1280,other=0).to(tl.float32)
    q_w=tl.load(q_gain+j,j<1280,other=0).to(tl.float32)
    qi=tl.rsqrt(tl.sum(a*a,0)*(1.0/1280.0)+1e-20)
    q=(a*qi*q_w).to(tl.bfloat16)
    if quant:
        v=q.to(tl.float32)
        step=tl.maximum(tl.max(tl.abs(v),0)*(1.0/127.0),1e-30)
        x=tl.extra.cann.libdevice.nearbyint(v/step)
        tl.store(out+row*1280+j,tl.maximum(-127.0,tl.minimum(127.0,x)).to(tl.int8),j<1280)
        tl.store(scale+row,step)
    else:
        tl.store(out+row*1280+j,q,j<1280)
    pg=tl.load(xy+row*xy_s)
    ix=tl.load(xy+row*xy_s+1)
    if (pg>=0)&(pg<npage)&(ix>=0)&(ix<block):
        k=tl.arange(0,512)
        h=tl.load(ab+row*ab_s+1280+k).to(tl.float32)
        g=tl.load(k_gain+k).to(tl.float32)
        inv=tl.rsqrt(tl.sum(h*h,0)*(1.0/512.0)+1e-20)
        val=(h*inv*g).to(tl.bfloat16).to(tl.float32)
        tail=extract_slice(val,offsets=(448,),sizes=(64,),strides=(1,))
        lane=tl.arange(0,64)
        cos=tl.load(c+row*c_s+lane).to(tl.float32)
        sin=tl.load(s+row*s_s+lane).to(tl.float32)
        sign=tl.where((lane&1)==0,-1.0,1.0)
        rot=tail*cos+tl.gather(tail,lane^1,0)*(sign*sin)
        y=insert_slice(val,rot,offsets=(448,),sizes=(64,),strides=(1,))
        off=pg.to(tl.int64)*p_s+ix*r_s
        tl.store(cache+off+k,y.to(tl.bfloat16))


def apply(attn,ab,cos,sin,md,quant):
    t=ab.size(0)
    q,k=attn.q_norm,attn.kv_norm
    xy=md.slot_mapping
    c=attn.dsa_attn.swa_cache_layer.kv_cache
    assert c.ndim==4 and c.shape[-2:]==(1,512) and c.stride(-1)==1 and c.dtype==torch.bfloat16
    assert xy.ndim==2 and xy.size(1)==2 and xy.stride(-1)==1 and xy.size(0)>=t
    assert q.variance_epsilon==k.variance_epsilon==1e-20 and attn.nope_head_dim==448
    assert q.weight.is_contiguous() and k.weight.is_contiguous() and ab.stride(1)==1
    for x in (cos,sin):
        assert x.size(0)>=t and x.size(-1)==64 and x.stride(-1)==1, (x.shape,x.stride())
    qr=ab.new_empty((t,1280),dtype=torch.int8 if quant else torch.bfloat16)
    scales=ab.new_empty((t,),dtype=torch.float32)
    _split_scatter[(t,)](ab,q.weight,k.weight,cos,sin,c,xy,qr,scales,ab.stride(0),cos.stride(0),
                          sin.stride(0),c.stride(0),c.stride(1),xy.stride(0),c.size(0),c.size(1),quant)
    if quant:return None,qr,scales
    return qr,*torch_npu.npu_dynamic_quant(qr)
