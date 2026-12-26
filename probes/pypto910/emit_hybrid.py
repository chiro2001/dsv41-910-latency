"""Splice the PTODSL device body into our own MIX source at build time."""
from pathlib import Path
import sys

kernel = Path(sys.argv[1]).read_text()
mix = Path(sys.argv[2]).read_text()
head = 'extern "C" __global__ AICORE void qkv_dot('
assert kernel.count(head)==1 and kernel.count('TMATMUL_ACC(')==1
inner = kernel[kernel.index(head):].replace(head, '__aicore__ inline void qkv_dot(')
assert 'PTOAS__' not in inner and 'TSTORE(' not in inner
first = mix.index('        ld.repeatTimes=S/32;')
last = mix.index('        fence<HardEvent::MTE1_MTE2>();', first)
original = mix[first:last]
fragment = """        for (int j=0;j<2;++j) {
            if(j) fence<HardEvent::M_MTE1>();
            hybrid::qkv_dot((p*S+j*S/2)*16,262144+(p&1)*131072+j*W*S/2,p==0 && j==0);
        }
"""
# Stage offsets are in bytes. Ascend C owns MTE2 prefetch, events between
# successive dot products, Fixpipe, mHC and Vector postprocessing.
pre = """#include "kernel_operator.h"
#if defined(__DAV_CUBE__)
#include "pto/pto-inst.hpp"
namespace hybrid {
using namespace pto;
""" + inner + """
}
#else
namespace hybrid { __aicore__ inline void qkv_dot(int64_t,int64_t,int32_t) {} }
#endif
"""
guard = 'const bool bf16=(mode==7);\n    if(bf16) mode=5;'
assert mix.count(guard)==1
mix = mix.replace(guard, 'const bool bf16=(mode>=7);\n    if(bf16) mode=12-mode;')
for name, src in [('pto',pre + mix.replace(original,fragment)), ('asc',mix)]:
    Path(name+'_mix.asc').write_text(src.replace('lx_roll','lx_'+name+'_roll')
                                      .replace('void roll(', 'void '+name+'_roll('))
