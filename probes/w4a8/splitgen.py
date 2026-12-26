"""Generate T6 variants reusing the gate kernel and its mHC rounding order."""
from pathlib import Path


def render():
    src=Path('gate.asc').read_text()
    src=src.replace('#include "fast/vector.h"','#include "fast/vector.h"\n#include "gate_split.h"')
    # Preserve the original split/dual schedules. Both consume gate.asc's
    # checked L1 ranges. The plain EP gate has its own prefetch schedule.
    constants='constexpr int D=512,Early=2048,Prefix=2048;'
    if src.count(constants)!=1:
        raise ValueError('Unexpected gate schedule')
    src=src.replace(constants,'constexpr int Early=Ahead?4096:0,Prefix=Ahead?0:1024;')
    src=src.replace('extern "C" __global__','template<int Parts,int D,bool Ahead>\n__global__')
    src=src.replace('lxr_ffn_gate','lx_split_gate').replace('launch_gate','launch_split')
    src=src.replace('GM_ADDR logits,int n','GM_ADDR logits,GM_ADDR bits,GM_ADDR sx,int n')
    src=src.replace('int n,int width) {\n    KERNEL_TASK', 'int tokens,int width) {\n    constexpr int n=6;\n    KERNEL_TASK')
    src=src.replace('if(id<3*n) finish','''if(id>=6*n-Parts*n && id<6*n)
            split_gate<Parts>(y,bits,sx,id%n,5-id/n);
        if(id<3*n) finish''')
    src=src.replace('int width,uint8_t** a)','int width,uint8_t** a,int mode)')
    old=src[src.index('    lx_split_gate<<<'):src.rindex(';')+1]
    src=src.replace(old,'\n'.join('    if(mode==%d) '%i+old.strip().replace('lx_split_gate<<<',
        'lx_split_gate<%d,%d,%d><<<'%(1+i%3,256<<((i//3)%2),i//6)).replace('a[16],n,width','a[16],a[17],a[18],n,width')
        for i in range(12)))
    assert 'gate<D,Prefix>' in src and src.count('lx_split_gate<')==12
    Path('tpbuild/splitgate.asc').write_text(src)


if __name__=='__main__':render()
