import torch
import triton
import triton.language as tl


@triton.jit
def _group(x,w,ws,xs,z,col,
           T:tl.constexpr,K:tl.constexpr,N:tl.constexpr,
           BN:tl.constexpr,BK:tl.constexpr,ORDER:tl.constexpr,
           SCALE:tl.constexpr,UNROLL:tl.constexpr):
    row=tl.arange(0,T)
    j=col+tl.arange(0,BN)
    y=tl.zeros((T,BN),dtype=tl.int32)
    for start in range(0,K,BK*UNROLL):
        for u in tl.static_range(UNROLL):
            k=start+u*BK+tl.arange(0,BK)
            a=tl.load(x+row[:,None]*K+k[None,:])
            if ORDER==0:
                b=tl.load(w+j[:,None]*K+k[None,:])
                y=tl.dot(a,tl.trans(b),y,out_dtype=tl.int32)
            elif ORDER==1:
                b=tl.load(w+k[:,None]*N+j[None,:])
                y=tl.dot(a,b,y,out_dtype=tl.int32)
            else:
                b=tl.load(w+col*K+(start+u*BK)*BN+tl.arange(0,BN)[:,None]*BK+tl.arange(0,BK)[None,:])
                y=tl.dot(a,tl.trans(b),y,out_dtype=tl.int32)
    a_scale=tl.load(xs+row).to(tl.float32)
    w_scale=tl.load(ws+j).to(tl.float32)
    fp=y.to(tl.float32)
    if SCALE==0:
        out=fp*(a_scale[:,None]*w_scale[None,:])
    elif SCALE==1:
        out=(fp*w_scale[None,:])*a_scale[:,None]
    else:
        out=(fp*a_scale[:,None])*w_scale[None,:]
    tl.store(z+row[:,None]*N+j[None,:],out.to(tl.bfloat16))


@triton.jit
def _balanced_qmm(x,w,ws,xs,z,T:tl.constexpr,K:tl.constexpr,N:tl.constexpr,
                  BN:tl.constexpr,BK:tl.constexpr,EXTRA:tl.constexpr,ORDER:tl.constexpr,
                  SCALE:tl.constexpr,UNROLL:tl.constexpr):
    pid=tl.program_id(0)
    if EXTRA>0:
        if pid<EXTRA:
            _group(x,w,ws,xs,z,pid*(BN+32),T,K,N,BN+32,BK,ORDER,SCALE,UNROLL)
        else:
            _group(x,w,ws,xs,z,pid*BN+EXTRA*32,T,K,N,BN,BK,ORDER,SCALE,UNROLL)
    else:
        _group(x,w,ws,xs,z,pid*BN,T,K,N,BN,BK,ORDER,SCALE,UNROLL)


def call(tile,x,packed,ws,xs):
    t,k=x.shape
    n=ws.numel()
    assert x.dtype==packed.dtype==torch.int8 and packed.numel()==n*k
    assert t in (5,6) and ws.dtype==torch.bfloat16 and xs.numel()==t and xs.dtype==torch.float32
    assert all(a.is_contiguous() and a.device==x.device for a in (x,packed,ws,xs))
    a,r=tile.widths(k,n)
    out=x.new_empty((t,n),dtype=torch.bfloat16)
    _balanced_qmm[(tile.parts,)](x,packed,ws,xs,out,t,k,n,a,tile.bk,r,
                                ('nk','kn','blocked').index(tile.order),
                                ('together','weight','token').index(tile.scales),tile.unroll)
    return out
