"""Generate T6 variants reusing the gate kernel and its mHC rounding order."""
from pathlib import Path


def render():
    src=Path('gate.asc').read_text()
    src=src.replace('#include "fast/vector.h"','#include "fast/vector.h"\n#include "gate_split.h"')
    src=src.replace('constexpr int W=32, D=256;', 'constexpr int W=32;')
    src=src.replace('__aicore__ inline void gate(', 'template<int D,bool Ahead>\n__aicore__ inline void gate(')
    src=src.replace('TPosition::B1,163840,W*H','TPosition::B1,196608,W*H')
    src=src.replace('    DataCopy(l1b,gm<B>(w)', '    if constexpr(!Ahead) DataCopy(l1b,gm<B>(w)')
    src=src.replace('extern "C" __global__','template<int Parts,int D,bool Ahead>\n__global__')
    src=src.replace('lxr_ffn_gate','lx_split_gate').replace('launch_gate','launch_split')
    src=src.replace('GM_ADDR logits,int n','GM_ADDR logits,GM_ADDR bits,GM_ADDR sx,int n')
    src=src.replace('int n,int width) {\n    KERNEL_TASK', 'int tokens,int width) {\n    constexpr int n=6;\n    KERNEL_TASK')
    # Lower 256 KiB still belong to the mHC projection. Start the upper
    # 256 KiB early, and transfer the last 64 KiB after the projection.
    src=src.replace('        preload_b();','''        preload_b();
        if constexpr(Ahead) {
            if(id*W<width) {
                auto slot=LocalTensor<B>(TPosition::B1,262144,W*4096);
                DataCopy(slot,gm<B>(proj)[id*W*H+W*1024],W*4096);
            }
        }''')
    start=src.index('            auto slot=LocalTensor<B>(TPosition::B1,163840')
    end=src.index('\n        }',start)
    src=src[:start]+'''            if constexpr(Ahead) {
                auto slot=LocalTensor<B>(TPosition::B1,196608,W*1024);
                DataCopy(slot,gm<B>(proj)[id*W*H],W*1024);
            } else {
                auto slot=LocalTensor<B>(TPosition::B1,262144,W*4096);
                DataCopy(slot,gm<B>(proj)[id*W*H+W*1024],W*4096);
            }'''+src[end:]
    src=src.replace('if(id<3*n) finish','''if(id>=6*n-Parts*n && id<6*n)
            split_gate<Parts>(y,bits,sx,id%n,5-id/n);
        if(id<3*n) finish''')
    src=src.replace('gate(y,proj','gate<D,Ahead>(y,proj')
    src=src.replace('int width,uint8_t** a)','int width,uint8_t** a,int mode)')
    old=src[src.index('    lx_split_gate<<<'):src.rindex(';')+1]
    src=src.replace(old,'\n'.join('    if(mode==%d) '%i+old.strip().replace('lx_split_gate<<<',
        'lx_split_gate<%d,%d,%d><<<'%(1+i%3,256<<((i//3)%2),i//6)).replace('a[16],n,width','a[16],a[17],a[18],n,width')
        for i in range(12)))
    assert 'gate<D,Ahead>' in src and src.count('lx_split_gate<')==12
    Path('tpbuild/splitgate.asc').write_text(src)


if __name__=='__main__':render()
