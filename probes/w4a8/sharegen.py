"""Reuse the W8A8 query projection's L1 pipeline for TP8 shared experts."""
from pathlib import Path
import os

s=Path(os.environ.get('QB8_SOURCE','../../qkv/qb8.asc')).read_text().split('#define QB_ARGS')[0]
s=s[s.index('#include'):]
s=s.replace('constexpr int K=1280, N=4096, P=3, D=128;', 'constexpr int N=5120,P=3;')
s=s.replace('template<int W,int Chunk>', 'template<int K,int Out,int W,int D,int Chunk>')
s=s.replace('TPosition::B1,32768','TPosition::B1,16*K')
s=s.replace('fp.dstStride=N;', 'fp.dstStride=Out;')
# The bounded shared branch reuses L1 and UB across output slices.
# Give each slice a distinct 1:2 FIX -> Vector notification.
s=s.replace('int col,int t,int mode) {','int col,int t,int mode,int signal=8) {')
s=s.replace('int sub,int cs,int ss) {','int sub,int cs,int ss,int signal=8) {')
s=s.replace('CrossCoreSetFlag<2,PIPE_FIX>(8);','if constexpr(K==288)CrossCoreSetFlag<2,PIPE_FIX>(signal);')
s=s.replace('CrossCoreWaitFlag(8);','CrossCoreWaitFlag(signal);')
assert s.count('int signal=8')==2 and s.count('(signal);')==2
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
// Six W8 blocks next to 18 W4 blocks on a 24-Cube device. On a 20-Cube
// device reserve only two for W8. Keep the 32- and 256-column packed weights.
template<int Blocks>
__global__ __aicore__ void lx_share_limited_up(GM_ADDR x,GM_ADDR w,GM_ADDR y,int t,int mode) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    static_assert(18%Blocks==0);
    for(int i=0;i<18/Blocks;++i) {
        cube<5120,576,32,1024,1024>(x,w,y,(i*Blocks+GetBlockIdx())*32,t,mode);
        if(i+1<18/Blocks)PipeBarrier<PIPE_ALL>();
    }
}
template<int Blocks>
__global__ __aicore__ void lx_share_limited_down(GM_ADDR x,GM_ADDR w,GM_ADDR ws,GM_ADDR xs,
                                              GM_ADDR raw,GM_ADDR y,int t,int mode) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    static_assert(20%Blocks==0 && 20/Blocks<=16);
    int id=GetBlockIdx();
    for(int i=0;i<20/Blocks;++i) {
        int flag=(Blocks==5?8:0)+i;
        if ASCEND_IS_AIC {
            cube<288,5120,256,96,96>(x,w,raw,(i*Blocks+id)*256,t,mode,flag);
        } else {
            vector<256,false,false>(raw,ws,xs,y,y,y,y,(i*Blocks+id/2)*256,t,id%2,0,0,flag);
        }
        if(i+1<20/Blocks)PipeBarrier<PIPE_ALL>();
    }
}
#define UP(W,D,C) lx_share_up<W,D,C><<<576/W,nullptr,stream>>>(x,w,y,t,mode)
extern "C" void shared_up(void* stream,uint8_t* x,uint8_t* w,uint8_t* y,int t,int mode){
    // Modes 0..13 also serve the standalone packed-weight probes.
    if(mode==17){lx_share_limited_up<6><<<6,nullptr,stream>>>(x,w,y,t,1);return;}
    if(mode==15){lx_share_limited_up<2><<<2,nullptr,stream>>>(x,w,y,t,1);return;}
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
    if(mode==5){lx_share_limited_down<5><<<5,nullptr,stream>>>(a[0],a[1],a[2],a[3],a[4],a[5],t,1);return;}
    if(mode==7){lx_share_limited_down<2><<<2,nullptr,stream>>>(a[0],a[1],a[2],a[3],a[4],a[5],t,1);return;}
    if(mode/2==0){DOWN(96,false,nullptr);}
    if(mode/2==1){DOWN(288,false,nullptr);}
}
extern "C" void shared_down_add(void* stream,int t,int mode,uint8_t** a){
    if(mode/2==0){DOWN(96,true,a[6]);}
    if(mode/2==1){DOWN(288,true,a[6]);}
}
'''
Path('tpbuild/share.asc').write_text(s)
