"""Change the W1 grid after a small prefix, keeping W8 sharing on its own stream."""
from pathlib import Path
import argparse
from generate import generate, once


def source():
    text = generate(20)
    begin = text.index("    template<", text.index("cursor-=cols;"))
    end = text.index("\n};", begin)
    early = once(text[begin:end], "void wave(", "void wave18(")
    late = once(once(once(early, "wave18(", "wave24("), "18u", "24u", 2),
                "if constexpr(W==256)", "if constexpr(W==192)")
    text = text[:begin] + early + "\n" + late + text[end:]
    snippet = '''
template<int Part>
__global__ __aicore__ void staged(GM_ADDR x, GM_ADDR info, GM_ADDR w, GM_ADDR scale,
                                 GM_ADDR raw, uint32_t prefix) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    Data a;
    a.init(x,info,w,scale,raw);
    uint64_t active=0;
#pragma unroll
    for (int i=0;i<6;i++)
        active |= a.info.GetValue(36+2*i) | (uint64_t(a.info.GetValue(37+2*i))<<32);
    active &= (1ull<<48)-1;
    uint64_t tail=active;
    for(uint32_t j=0;j<prefix;j++) tail &= tail-1;
    if constexpr(Part!=2) {
        if(GetBlockIdx()<18) a.wave18<5120,4608,256,1024,256,209>(active^tail);
    }
    if constexpr(Part!=1) a.wave24<5120,4608,192,1280,256,209>(tail);
    a.end();
}
'''
    text = text[:text.index('// The 18 W1 producers')] + snippet + text[text.index('extern "C" void launch_wave'):]
    base = text[:text.rindex(" switch(mode){")]
    return base + '''
    if (mode==0) {
        lx_e17_up<5120,4608,256,1024,256,209><<<18,nullptr,stream>>>(x,labels,w,scale,raw,0,first);
    } else if (mode<=5) {
        staged<0><<<24,nullptr,stream>>>(x,labels,w,scale,raw,mode-1);
    } else {
        staged<1><<<18,nullptr,stream>>>(x,labels,w,scale,raw,mode-5);
        staged<2><<<24,nullptr,stream>>>(x,labels,w,scale,raw,mode-5);
    }
    lx_e15_pack<<<36,nullptr,stream>>>(raw,info,bias,scales,out,ts,labels,idx,first);
    down::lx_ep8_gemm<2304,5120,256,1152,192><<<20,nullptr,stream>>>(out,info,dw,ds,dy,36,48,0);
}
'''


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('output', type=Path)
    p.parse_args().output.write_text(source())
