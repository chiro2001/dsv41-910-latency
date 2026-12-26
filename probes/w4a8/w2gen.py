"""Build the fixed TP8 W2 path from the slot kernel, keeping its Fixpipe and scales."""
from pathlib import Path

# W in columns, L0 K step. Last K step may be shorter. Step 0 keeps NZ.
TILES=[(1024,0),(640,0),(512,0),(320,0),(1024,64),(640,64),
       (512,64),(320,64)]


def render():
    src=Path('tpbuild/slots.asc').read_text().replace('lx_slots_gemm','lx_w2_tile')
    src=src.replace('DataCopy(dest, src, cp);','DataCopy(dest,src,W*SL/2);')
    src=src.replace('K%SL == 0 && SL%VK == 0 && VK%64 == 0','K==SL && (VK%64 == 0)')
    src=src.replace('step+=VK','step+=(VK ? VK : 64)')
    src=src.replace('LoadData2dParams la{0, VK/64, 1, 0, 0, false, 0};',
                    '''uint32_t dk=VK ? (step+VK>SL ? SL-step : VK) : 64;
                LoadData2dParams la{0, static_cast<uint8_t>(dk/64), 1, 0, 0, false, 0};''')
    a=src.index('                LoadData2dTransposeParams lb')
    b=src.index('                SetFlag<HardEvent::MTE1_M>',a)
    src=src[:a]+'''                if constexpr(VK==0) {
                    LoadData2dTransposeParams lb{0, W/64, SL/64, 3, 0, inc};
                    LoadDataWithTranspose(b, bx[step*64], lb);
                } else {
                    static_assert((VK/64)*(W/16)<=255);
                    LoadData2DParams lb{};
                    lb.srcStride=1;
                    lb.repeatTimes=(dk/64)*(W/16);
                    PipeBarrier<PIPE_MTE1>();
                    LoadData(b,bx[step*W],lb);
                    PipeBarrier<PIPE_MTE1>();
                }
'''+src[b:]
    src=src.replace('mm.k = VK;', 'mm.k = dk;')
    src=src.replace('uint32_t pos = task / cols;', '''uint32_t pos = schedule & 2 ? task % 36 : task / cols;
            uint32_t id = schedule & 2 ? task / 36 : task % cols;''')
    src=src.replace('(task % cols)*W','id*W')
    src=src[:src.index('    if(rows!=36')]
    src+='    if(rows!=36 || experts!=384 || k!=320 || n!=5120) return;\n'
    for i,(w,vk) in enumerate(TILES):
        assert 5120%w==0 and w*vk<=65536 and w%64==0
        src+=f'    if(width=={i}) {{ STREAM_LAUNCH(320,5120,{w},320,{vk}); }}\n'
    Path('tpbuild/w2.asc').write_text(src+'}\n')


if __name__=='__main__':
    render()
