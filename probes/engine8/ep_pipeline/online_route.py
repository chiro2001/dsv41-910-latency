"""Generate the local 51-slot T6 W1, pack and W2 path for the online SIO probe."""
import argparse
from pathlib import Path

from generate import generate, once


def source():
    base = generate(20)
    up = base[:base.index('extern "C" void u15')]
    up = once(up, 'active&=(1ull<<48)-1;', 'active&=(1ull<<51)-1;')
    up = once(up, 'if constexpr(W==256)', 'if constexpr(W==192)', 2)
    act = base[base.index('// Small-M vector'):base.index('extern "C" void a15')]
    act = once(act, 'if(eid>=48)', 'if(eid>=54)')
    act = once(act, 'labels.GetValue(j)-first>=48', 'labels.GetValue(j)-first>=54')
    start = act.index('    DataCopy(src,raw[')
    end = act.index('    unsigned rank=', start)
    act = act[:start]+'''    if(eid<51){
        DataCopy(src,raw[(eid*6+(r/6))*2*n],2*n);
        DataCopy(offset,bias[eid*n],n);
    }
    float scale=scales.GetValue(r/6);
''' + act[end:]
    act = once(act, '    meta.SetValue(8,(eid<<8)|hits);', '''    // 64..111 retain the original owner's bias identity. W2 stops
    // at these tags. Merge decodes the low six bits of the expert.
    uint32_t tag=eid;
    if(eid>=51) tag=64+((g.GetValue(50)>>(8*(eid-51)))&63);
    meta.SetValue(8,(tag<<8)|hits);''')
    act = once(act, '    row=rank;', '    if(eid>=51) return;\n    row=rank;')
    down = base[base.index('namespace down {'):base.index('// The 18 W1 producers')]
    down = once(down, 'rows==36 && experts==48', 'rows==36 && experts==51')
    return up + act + down + '''
extern "C" void launch_wave(void* stream, GM_ADDR x, GM_ADDR labels, GM_ADDR w, GM_ADDR scale, GM_ADDR raw, GM_ADDR info,
    GM_ADDR bias, GM_ADDR scales, GM_ADDR out, GM_ADDR ts, GM_ADDR idx, GM_ADDR dw, GM_ADDR ds, GM_ADDR dy,
    uint32_t first, int mode) {
    lx_e17_up<5120,4608,192,1280,256,209><<<24,nullptr,stream>>>(x,labels,w,scale,raw,0,0);
    lx_e15_pack<<<36,nullptr,stream>>>(raw,info,bias,scales,out,ts,labels,idx,0);
    down::lx_ep8_gemm<2304,5120,256,1152,192><<<20,nullptr,stream>>>(out,info,dw,ds,dy,36,51,0);
}
'''


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('output', type=Path)
    p.parse_args().output.write_text(source())
