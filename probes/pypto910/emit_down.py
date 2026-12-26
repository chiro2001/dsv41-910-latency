"""Link our A3 INT4 down projection to a PTODSL or Ascend C vector epilogue."""
from pathlib import Path
import sys

ref=Path(sys.argv[2])
kernel=Path(sys.argv[1]).read_text()
signature='extern "C" __global__ AICORE void restore_sum('
assert kernel.count(signature)==1
helper=kernel[kernel.index(signature):].replace(signature,'__aicore__ inline void restore_sum(')
assert 'PTOAS__' not in helper and 'TSTORE(' not in helper
pre='''#include "kernel_operator.h"
#if defined(__DAV_VEC__)
#include "pto/pto-inst.hpp"
namespace hybrid {
using namespace pto;
''' + helper + '''
}
#else
namespace hybrid { __aicore__ inline void restore_sum(int64_t) {} }
#endif
'''
cube=(ref/'tpbuild/slots.asc').read_text()
cube=cube[:cube.index('template<uint32_t K, uint32_t N, uint32_t W, uint32_t SL, uint32_t VK>\n__global__')]
epi=(ref/'epilogue.asc').read_text().split('extern "C" void restore(')[0]
epi=epi.replace('template<int T,int K,int SPLIT,bool DEQ>', '''__aicore__ inline void sync_down(){ PipeBarrier<PIPE_ALL>();SyncAll<false>(); }
template<int T,int K,int SPLIT,bool DEQ,bool EARLY,bool DSL>''')
epi=epi.replace('__global__ __aicore__ void lx_restore(', '__aicore__ inline void mix_restore(')
epi=epi.replace('    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);\n    TPipe pipe;', '')
copies='''            DataCopy(a[j*D],gm<half>(x)[2*rank[j]*H+off],D);
            DataCopy(a[L+j*D],gm<half>(x)[(2*rank[j]+1)*H+off],D);'''
assert epi.count(copies)==1
epi=epi.replace(copies,'            if constexpr(!EARLY){\n'+copies+'\n            }')
epi=epi.replace('    signal<HardEvent::MTE2_V>();','''    if constexpr(EARLY) {
        sync_down();
        #pragma unroll
        for(int j=0;j<K;j++){
''' + copies + '''
        }
    }
    signal<HardEvent::MTE2_V>();''')
math='''        Muls(v,v,16.0f,L);PipeBarrier<PIPE_V>();
        Add(v,v,v[L],L);PipeBarrier<PIPE_V>();
        Add(v,v,b,L);PipeBarrier<PIPE_V>();'''
assert epi.count(math)==1 and epi.count('sync_down();')==1
epi=epi.replace(math,'''        if constexpr(DSL){
            static_assert(L==6144);
            hybrid::restore_sum(4096);
        } else {
'''+math+'\n        }')
Path('mix_down.asc').write_text(pre+cube+epi+Path('mix_tail.asc.in').read_text())
