"""Derived NZ W1. Compute 576 output columns using 2 independent column
stripes of widths 320 and 256, or three 192-column stripes. No W2 changes.
"""
from pathlib import Path

cube=Path('tpbuild/slots.asc').read_text()
cube=cube.replace('lx_slots_gemm','lx_narrow_gemm')
cube=cube.replace('static_assert(N%W == 0 && W%64', 'static_assert(N==640 && W%64')
cube=cube.replace('fp.dstStride = N;', 'fp.dstStride = 576;').replace('y[row*N+col]', 'y[row*576+col]')
cube=cube.replace('constexpr uint32_t cols = N/W;', 'constexpr uint32_t cols = W==192 ? 3 : 2;')
line='            product<K,N,W,SL,VK>(2*pos, 2*m, eid, (task % cols)*W, schedule);'
assert cube.count(line)==1 and 'fp.dstStride = 576;' in cube
cube=cube.replace(line,'''            if constexpr(W==192) {
                product<K,N,192,1280,256>(2*pos,2*m,eid,(task%3)*192,schedule);
            } else {
                bool right = (task&1) ^ ((task/24)&1);
                if(right) product<K,N,256,1280,256>(2*pos,2*m,eid,320,schedule);
                else product<K,N,320,1024,128>(2*pos,2*m,eid,0,schedule);
            }''')
cube=cube.replace('if(k==320 && n==5120 && width==1024){ STREAM_LAUNCH(320,5120,1024,320,64); }',
              'if(k==5120 && n==640 && width==192){ STREAM_LAUNCH(5120,640,192,1280,256); }')
Path('tpbuild/narrow.asc').write_text(cube)

vec=Path('vec320.asc').read_text()
vec=vec[:vec.index('extern "C" void launch_vec')]
vec=vec.replace('lx_v320','lx_v576').replace('bias[eid*n]','bias[eid*640]')
vec=vec.replace('constexpr uint32_t i=n/2;', '''// Slots 288..319 contain a copy of columns 576..607.
    // Their paired up channels 608..639 stay zero in both layouts.
    Muls(value[576],value[288],1.0f,32);
    Duplicate(value[608],0.0f,32);
    PipeBarrier<PIPE_V>();
    constexpr uint32_t i=320;''')
assert 'Muls(value[576]' in vec and 'bias[eid*640]' in vec
vec+='''
extern "C" void launch_narrow(void *stream,uint8_t *raw,uint8_t *info,uint8_t *bias,
    uint8_t *scales,uint8_t *out,uint8_t *ts,int n,int experts,int rows,int opt){
    lx_v576<576,1,true><<<rows,nullptr,stream>>>(raw,info,bias,scales,out,ts,experts);
}
'''
Path('tpbuild/vec576.asc').write_text(vec)
