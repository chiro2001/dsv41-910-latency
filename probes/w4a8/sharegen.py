"""Reuse the W8A8 query projection's L1 pipeline for TP8 shared experts."""
from pathlib import Path
import os

s=Path(os.environ.get('QB8_SOURCE','../../qkv/qb8.asc')).read_text().split('#define QB_ARGS')[0]
s=s[s.index('#include'):]
s=s.replace('constexpr int K=1280, N=4096, P=3, D=128;', 'constexpr int N=5120,P=3;')
s=s.replace('template<int W,int Chunk>', 'template<int K,int Out,int W,int D,int Chunk>')
s=s.replace('TPosition::B1,32768','TPosition::B1,16*K')
s=s.replace('fp.dstStride=N;', 'fp.dstStride=Out;')
s=s.replace('CrossCoreSetFlag<2,PIPE_FIX>(8);','if constexpr(K==288)CrossCoreSetFlag<2,PIPE_FIX>(8);')
assert 'fp.dstStride=Out;' in s and 'if constexpr(K==288)' in s
# Reuse the template's spare address only in the non-RoPE output.
before='    DataCopy(wb,gm<B>(ws)[col],W);'
s=s.replace('template<int W,bool Tail>','template<int W,bool Tail,bool Merge>')
s=s.replace(before,'''    auto routed=ub<B>(28672,L);
    auto residual=ub<float>(30720,L);
    if constexpr(Merge) {
        static_assert(!Tail);
        DataCopy(routed,gm<B>(cos)[r0*N+col],DataCopyParams{rows,W/16,(N-W)/16,0});
    }
'''+before)
s=s.replace('    Brcb(sf[64]', '''    if constexpr(Merge)Cast(residual,routed,RoundMode::CAST_NONE,rows*W);
    Brcb(sf[64]''')
end='    sync1<HardEvent::V_MTE3>();'
s=s.replace(end,'''    if constexpr(Merge){
        // Keep the shared expert's BF16 rounding before the final BF16 addition.
        Cast(yf,yb,RoundMode::CAST_NONE,rows*W);vb();
        Add(yf,yf,residual,rows*W);vb();
        Cast(yb,yf,RoundMode::CAST_RINT,rows*W);vb();
    }
'''+end)
assert s.count('if constexpr(Merge)')==3
s+='''
template<int W,int D,int Chunk>
__global__ __aicore__ void lx_share_up(GM_ADDR x,GM_ADDR w,GM_ADDR y,int t,int mode) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    cube<5120,576,W,D,Chunk>(x,w,y,GetBlockIdx()*W,t,mode);
}
template<int Chunk,bool Merge>
__global__ __aicore__ void lx_share_down(GM_ADDR x,GM_ADDR w,GM_ADDR ws,GM_ADDR xs,
                                         GM_ADDR raw,GM_ADDR y,GM_ADDR routed,int t,int mode) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    int id=GetBlockIdx();
    if ASCEND_IS_AIC {cube<288,5120,256,96,Chunk>(x,w,raw,id*256,t,mode);}
    else {vector<256,false,Merge>(raw,ws,xs,routed,y,y,y,id/2*256,t,id%2,0,0);}
}
#define UP(W,D,C) lx_share_up<W,D,C><<<576/W,nullptr,stream>>>(x,w,y,t,mode)
extern "C" void shared_up(void* stream,uint8_t* x,uint8_t* w,uint8_t* y,int t,int mode){
    if(mode/2==0){UP(32,1024,1024);}
    if(mode/2==1){UP(32,512,1024);}
    if(mode/2==2){UP(32,640,1280);}
    if(mode/2==3){UP(48,640,1280);}
    if(mode/2==4){UP(48,512,1024);}
    if(mode/2==5){UP(64,512,1024);}
    if(mode/2==6){UP(64,256,1280);}
}
#define DOWN(C,A,R) lx_share_down<C,A><<<20,nullptr,stream>>>(a[0],a[1],a[2],a[3],a[4],a[5],R,t,mode)
// Preserve the six-pointer ABI used by share.py and the standalone probes.
extern "C" void shared_down(void* stream,int t,int mode,uint8_t** a){
    if(mode/2==0){DOWN(96,false,nullptr);}
    if(mode/2==1){DOWN(288,false,nullptr);}
}
extern "C" void shared_down_add(void* stream,int t,int mode,uint8_t** a){
    if(mode/2==0){DOWN(96,true,a[6]);}
    if(mode/2==1){DOWN(288,true,a[6]);}
}
'''
Path('tpbuild/share.asc').write_text(s)
