"""Specialize the two MSD reconstruction passes. Keep activation rounding explicit."""
from pathlib import Path
s=Path('../../moe/a3_vector.asc').read_text()
src=s[:s.index('extern "C" __global__')]
body=s[s.index('extern "C" __global__ __aicore__ void lx_sparse_merge'):s.index('extern "C" void lx_pack_launch')]
body=body.replace('extern "C" __global__ __aicore__ void lx_sparse_merge(','''template<uint32_t n, int pitch, bool plain>
__global__ __aicore__ void lx_v320(''')
body=body.replace('uint32_t n, uint32_t experts, uint32_t split','uint32_t experts').replace('if (n == H)', 'if constexpr (n == H)').replace('if (split)', 'if constexpr (true)')
body=body.replace('float scale = scales.GetValue(row);','float scale = scales.GetValue(n==H ? row*pitch : row);')
body=body.replace('store_one(ts[row], scalar);','''if constexpr (pitch==1) store_one(ts[row],scalar);
    else DataCopy(ts[row*pitch],scalar,8);''')
body=body.replace('    SwiGLU<float, false>(act, up, gate, 1.0f, work, i);','''    if constexpr (plain) {
        Muls(act,gate,-1.0f,i);
        PipeBarrier<PIPE_V>();
        Exp(act,act,i);
        PipeBarrier<PIPE_V>();
        Adds(act,act,1.0f,i);
        PipeBarrier<PIPE_V>();
        Div(act,gate,act,i);
        PipeBarrier<PIPE_V>();
        Mul(act,up,act,i);
    } else SwiGLU<float, false>(act,up,gate,1.0f,work,i);''')
body=body.replace('uint32_t i = n/2;','constexpr uint32_t i=n/2;')
src+=body+'''
extern "C" void launch_vec(void *stream,uint8_t *raw,uint8_t *info,uint8_t *bias,
    uint8_t *scales,uint8_t *out,uint8_t *ts,int n,int experts,int rows,int opt){
#define VK(N,P,T) lx_v320<N,P,T><<<rows,nullptr,stream>>>(raw,info,bias,scales,out,ts,experts)
    if(n==640){
        if(opt==0){VK(640,1,false);}
        if(opt==1){VK(640,8,false);}
        if(opt==2){VK(640,1,true);}
        if(opt==3){VK(640,8,true);}
    } else {
        if(opt&1){VK(5120,8,true);} else {VK(5120,1,true);}
    }
}
'''
Path('vec320.asc').write_text(src)
