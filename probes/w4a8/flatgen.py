"""Specialize the T=6 path for original Top-K order. All experts must be local."""
from pathlib import Path


def gate():
    # Reuse exactly the quantizer that feeds the sorted-slot MMAD.
    kernel=Path('../../moe/a3_kernels.asc').read_text()
    def part(a,b):
        return kernel[kernel.index(a):kernel.index(b,kernel.index(a))]
    body=part('    LocalTensor<float> peak(', '    WaitFlag<HardEvent::MTE2_S>')
    body+=part('    DataCopy(in, x[', '    // Stable rank').replace('(r/K)*H','token*H')
    body+=part('    WaitFlag<HardEvent::V_S>(EVENT_ID0);\n    float scale', '    if constexpr (Split)')
    src=Path('gate.asc').read_text().replace('lxr_ffn_gate','lxr_flat_gate').replace('launch_gate','launch_flat')
    src=src.replace('#include "cube.h"', '#include "cube.h"\n#include "a3_nibbles.h"')
    src=src.replace('constexpr int W=32', '''template<HardEvent E>
__aicore__ inline void barrier() { fence<E>(); }
__aicore__ inline void split(GM_ADDR input, GM_ADDR dst, GM_ADDR scales, int token) {
    // ReduceMax allocates event IDs from the current TPipe, including in isolated launches.
    TPipe pipe;
    auto x=gm<B>(input);
'''+body+'''
    auto sigma=ub<float>(288,8);
    sigma.SetValue(0,scale);
    fence<HardEvent::S_MTE3>();
    DataCopyPad(gm<float>(scales)[token],sigma,DataCopyExtParams{1,4,0,0,0});
    PipeBarrier<PIPE_V>();
    lx_split::split_row(out,gm<int8_t>(dst)[token*H],H);
}
constexpr int W=32''')
    src=src.replace('GM_ADDR logits,int n','GM_ADDR logits,GM_ADDR bits,GM_ADDR sx,int n')
    src=src.replace('a[16],n,width','a[16],a[17],a[18],n,width')
    src=src.replace('if(id<3*n) finish', 'if(id>=3*n && id<4*n) split(y,bits,sx,id-3*n);\n        if(id<3*n) finish')
    Path('tpbuild/flatgate.asc').write_text(src)


def matrices():
    src=Path('tpbuild/s4.asc').read_text().replace('lx_s4_gemm','lx_flat_up')
    src=src.replace('info.GetValue(pos)>>8','info.GetValue(pos)')
    src=src.replace('x[row*(K/2)]','x[(row/12)*K]')
    lines=[l for l in src.splitlines() if 'if(width==' not in l or 'if(width==13)' in l]
    assert sum('if(width==13)' in s for s in lines)==1
    Path('tpbuild/flatup.asc').write_text('\n'.join(lines)+'\n')
    src=Path('tpbuild/vec576.asc').read_text().replace('lx_v576','lx_flat_act').replace('launch_narrow','launch_flat_act')
    src=src.replace('info.GetValue(row) >> 8','info.GetValue(row)').replace('n==H ? row*pitch : row','row/6')
    Path('tpbuild/flatact.asc').write_text(src)
    src=Path('tpbuild/w2.asc').read_text().replace('lx_w2_tile','lx_flat_down')
    start=src.index('            uint32_t eid = entry >> 8;')
    end=src.index('            product<K,N,W,SL,VK>',start)
    src=src[:start]+'''            uint32_t eid=entry, m=1;
            if(eid>=experts) continue;
'''+src[end:]
    Path('tpbuild/flatdown.asc').write_text(src)


if __name__=='__main__':
    gate()
    matrices()
