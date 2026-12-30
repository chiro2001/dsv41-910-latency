"""Generate the three-launch T6 diagnostic, with a separate ring for each logical lane."""
import argparse
from pathlib import Path
from generate import generate, once

RING = """
struct Recorder {
    uint64_t a,b,c,d;
    __aicore__ inline void finish(GM_ADDR log, unsigned offset, uint64_t mask) {
        unsigned lane=offset+GetBlockIdx();
        GlobalTensor<uint64_t> head;
        head.SetGlobalBuffer((__gm__ uint64_t*)(log+lane*128));
        DataCacheCleanAndInvalid<uint64_t,CacheLine::SINGLE_CACHE_LINE,DcciDst::CACHELINE_OUT>(head);
        __asm__ __volatile__("":::"memory");
        uint64_t epoch=head.GetValue(0);
        GlobalTensor<uint64_t> row;
        row.SetGlobalBuffer((__gm__ uint64_t*)(log+((1+(epoch&63))*74+lane)*128));
        row.SetValue(0,epoch+1);
        row.SetValue(1,a);
        row.SetValue(2,b);
        row.SetValue(3,c);
        row.SetValue(4,d);
        row.SetValue(5,mask);
        head.SetValue(0,epoch+1);
        __asm__ __volatile__("":::"memory");
        DataCacheCleanAndInvalid<uint64_t,CacheLine::SINGLE_CACHE_LINE,DcciDst::CACHELINE_OUT>(row);
        DataCacheCleanAndInvalid<uint64_t,CacheLine::SINGLE_CACHE_LINE,DcciDst::CACHELINE_OUT>(head);
    }
};
"""


def source():
    base = generate(20).split('// The 18 W1 producers')[0]
    up = base[base.index("template<uint32_t K,uint32_t N", base.index("}  // namespace")):base.index('extern "C" void u15')]
    up = once(up, "lx_e17_up(", "profile_up(")
    up = once(up, "uint32_t first)", "uint32_t first, GM_ADDR log)")
    up = once(up, "    Data a;", "    Recorder r; r.a=GetSystemCycle(); Data a;")
    up = once(up, "    a.run<", "    r.b=GetSystemCycle(); a.run<")
    up = once(up, "    a.end();", """    r.c=GetSystemCycle();
    a.end();
    r.d=GetSystemCycle();
    uint64_t mask=0;
    if(GetBlockIdx()==0) {
        GlobalTensor<uint32_t> g;
        g.SetGlobalBuffer((__gm__ uint32_t*)info);
        for(int t=0;t<6;t++) mask|=g.GetValue(36+2*t)|(uint64_t(g.GetValue(37+2*t))<<32);
    }
    r.finish(log,0,mask);""")
    down = base[base.rindex('template<uint32_t K, uint32_t N, uint32_t W, uint32_t SL, uint32_t VK>'):]
    down = once(down, 'lx_ep8_gemm(', 'profile_down(')
    down = once(down, 'uint32_t schedule)', 'uint32_t schedule,GM_ADDR log)')
    down = once(down, '    TPipe pipe;', '    Recorder r; r.a=GetSystemCycle(); TPipe pipe;')
    down = once(down, '    data.run<', '    r.b=GetSystemCycle(); data.run<')
    down = once(down, '    data.end();', '''    r.c=GetSystemCycle();
    data.end();
    r.d=GetSystemCycle();
    r.finish(log,54,0);''')
    return base+RING+up+'namespace down {\n'+down+"""
__global__ __aicore__ void profile_pack(GM_ADDR raw,GM_ADDR info,GM_ADDR bias,GM_ADDR scales,
    GM_ADDR out,GM_ADDR ts,GM_ADDR labels,GM_ADDR idx,uint32_t first,GM_ADDR log) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    Recorder r;
    r.a=GetSystemCycle();r.b=r.a;
    pack_row(raw,info,bias,scales,out,ts,labels,idx,first);
    r.c=GetSystemCycle();r.d=r.c;
    r.finish(log,18,0);
}
extern "C" void route_clock(void* stream, GM_ADDR x,GM_ADDR labels,GM_ADDR w,GM_ADDR scale,
    GM_ADDR raw,GM_ADDR info,GM_ADDR bias,GM_ADDR scales,GM_ADDR out,GM_ADDR ts,GM_ADDR idx,
    GM_ADDR dw,GM_ADDR ds,GM_ADDR dy,GM_ADDR log,uint32_t first) {
    profile_up<5120,4608,256,1024,256,209><<<18,nullptr,stream>>>(x,labels,w,scale,raw,0,first,log);
    profile_pack<<<36,nullptr,stream>>>(raw,info,bias,scales,out,ts,labels,idx,first,log);
    down::profile_down<2304,5120,256,1152,192><<<20,nullptr,stream>>>(out,info,dw,ds,dy,36,48,0,log);
}
"""


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.parse_args().output.write_text(source())
