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
s+='''
template<int W,int D,int Chunk>
__global__ __aicore__ void lx_share_up(GM_ADDR x,GM_ADDR w,GM_ADDR y,int t,int mode) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    cube<5120,576,W,D,Chunk>(x,w,y,GetBlockIdx()*W,t,mode);
}
template<int Chunk>
__global__ __aicore__ void lx_share_down(GM_ADDR x,GM_ADDR w,GM_ADDR ws,GM_ADDR xs,
                                         GM_ADDR raw,GM_ADDR y,int t,int mode) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    int id=GetBlockIdx();
    if ASCEND_IS_AIC {cube<288,5120,256,96,Chunk>(x,w,raw,id*256,t,mode);}
    else {vector<256,false>(raw,ws,xs,y,y,y,y,id/2*256,t,id%2,0,0);}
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
#define DOWN(C) lx_share_down<C><<<20,nullptr,stream>>>(a[0],a[1],a[2],a[3],a[4],a[5],t,mode)
extern "C" void shared_down(void* stream,int t,int mode,uint8_t** a){
    if(mode/2==0){DOWN(96);}
    if(mode/2==1){DOWN(288);}
}
'''
Path('tpbuild/share.asc').write_text(s)
