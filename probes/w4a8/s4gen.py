"""TP8 W1. Use the same L1 and L0 ping-pong protocol for NZ and transposed W."""
from pathlib import Path

# mode -> (output tile, K per L1 read, K per dot). Mode 0 keeps the NZ stream.
SHAPES=[(192,1280,256),(288,1024,128),(144,2560,320),(192,1280,256),
        (96,2560,640),(288,640,128),(144,1280,320),(192,640,320),
        (288,512,128),(144,640,320),(96,1280,640)]


def render():
    src=Path('tpbuild/narrow.asc').read_text().replace('lx_narrow_gemm','lx_s4_gemm')
    src='#include "kernel_operator.h"\n#include "s4tiles.hpp"\n'+src
    src=src.replace('uint32_t SL, uint32_t VK>', 'uint32_t SL, uint32_t VK, bool Packed, bool PTO>')
    src=src.replace('uint32_t W, uint32_t SL>', 'uint32_t W, uint32_t SL, bool Packed>')
    src=src.replace('read_b<K,W,SL>', 'read_b<K,W,SL,Packed>')
    src=src.replace('auto src = w[base + part * SL * 32];',
                    'auto src = w[base + part * SL * (Packed ? W/2 : 32)];')
    src=src.replace('DataCopy(dest, src, cp);',
                    'if constexpr(Packed) DataCopy(dest,src,W*SL/2); else DataCopy(dest, src, cp);')
    src=src.replace('N==640 && W%64 == 0','N==640 && W%16==0 && 576%W==0')
    src=src.replace('static_cast<uint64_t>(channel) * (K/2)',
                    'static_cast<uint64_t>(Packed ? eid*576+col : channel) * (K/2)')
    a=src.index('                LoadData2dTransposeParams lb')
    b=src.index('                SetFlag<HardEvent::MTE1_M>',a)
    src=src[:a]+'''                if constexpr(Packed) {
                    static_assert((VK/64)*(W/16)<=255);
                    LoadData2DParams lb{};
                    lb.srcStride=1;
                    lb.repeatTimes=(VK/64)*(W/16);
                    PipeBarrier<PIPE_MTE1>();
                    LoadData(b,bx[step*W],lb);
                    PipeBarrier<PIPE_MTE1>();
                } else {
'''+src[a:b]+'''                }
'''+src[b:]
    a=src.index('                MmadParams mm')
    b=src.index('                SetFlag<HardEvent::M_MTE1>',a)
    src=src[:a]+'''                if constexpr(PTO) {
                    s4tiles::issue<VK,W>((uint64_t)a.GetPhyAddr(),(uint64_t)b.GetPhyAddr(),
                                          (uint64_t)co.GetPhyAddr(),part==0 && step==0);
                } else {
'''+src[a:b]+'''                }
'''+src[b:]
    a=src.index('        constexpr uint32_t cols =')
    b=src.index('    }\n};',a)
    src=src[:a]+'''        constexpr uint32_t cols=576/W;
        for(uint32_t j=GetBlockIdx();j<36*cols;j+=24) {
            uint32_t pos=j/cols;
            uint32_t eid=info.GetValue(pos)>>8;
            if(eid>=experts) continue;
            product<K,N,W,SL,VK,Packed,PTO>(2*pos,2,eid,(j%cols)*W,schedule);
        }
'''+src[b:]
    src=src.replace('data.run<K,N,W,SL,VK>', 'data.run<K,N,W,SL,VK,Packed,PTO>')
    src=src.replace('STREAM_LAUNCH(K,N,W,SL,VK)', 'STREAM_LAUNCH(K,N,W,SL,VK,P,F)')
    src=src.replace('lx_s4_gemm<K,N,W,SL,VK>', 'lx_s4_gemm<K,N,W,SL,VK,P,F>')
    src=src[:src.index('    if(rows!=36')]
    src+='    if(rows!=36 || experts!=384 || k!=5120 || n!=640) return;\n'
    for i,(w,sl,vk) in enumerate(SHAPES):
        assert 5120%sl==0 and sl%vk==0 and 576%w==0 and w*sl//2<=192*1024
        for use_pto in [0,1]:
            src+=f'    if(width=={i*2+use_pto}) {{ STREAM_LAUNCH(5120,640,{w},{sl},{vk},{int(i>0)},{use_pto}); }}\n'
    assert src.count('read_b<K,W,SL,Packed>')==3
    Path('tpbuild/s4.asc').write_text(src+'}\n')


if __name__=='__main__':
    render()
