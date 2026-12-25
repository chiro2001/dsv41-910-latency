#include <cstdio>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include "tikicpulib.h"
#include "basic.h"
#include "quant.h"

constexpr int T=6,width=5120;
struct Packet {
    uint16_t y[T*width];
    int8_t qref[T*width],q[T*width];
    float sref[T],s[T];
    int n, mode;
};
template<typename V> uint8_t* ptr(V *p) { return reinterpret_cast<uint8_t*>(p); }
uint16_t roundbf(float f) {
    uint32_t u; std::memcpy(&u,&f,4);
    return uint16_t((u+0x7fffu+((u>>16)&1))>>16);
}
void candidate(GM_ADDR packet) {
    auto& p=*reinterpret_cast<Packet*>(packet);
    for(int i=0;i<p.n;++i) {
        DataCopy(ub<B>(0,width),gm<B>(ptr(p.y))[i*width],width);
        fence<HardEvent::MTE2_V>();
        quantize_y(ptr(p.q),ptr(p.s),i,p.mode);
        PipeBarrier<PIPE_ALL>();
    }
}
float expand(uint16_t b) {
    uint32_t u=uint32_t(b)<<16; float f;
    std::memcpy(&f,&u,4); return f;
}
void reference(Packet& p) {
    for(int row=0;row<p.n;++row) {
        auto begin=row*width,end=begin+width;
        float amax=0.f;
        for(int i=begin;i<end;++i) amax=std::fmax(amax,std::fabs(expand(p.y[i])));
        p.sref[row]=amax*(1.f/127.f);
        float factor=amax==0 ? 0.f : 127.f/amax;
        for(int i=begin;i<end;++i) p.qref[i]=std::nearbyint(expand(p.y[i])*factor);
    }
}
int main() {
    auto* p=static_cast<Packet*>(GmAlloc(sizeof(Packet)));
    SetKernelMode(KernelMode::AIV_MODE);
    std::mt19937 rng(9187);
    std::normal_distribution<float> dist(0.f,1.f);
    int total=0;
    for(int n:{6,5}) {
        std::memset(p,0,sizeof(Packet)); p->n=n;
        for(int i=0;i<n*width;++i) {
            auto v=dist(rng);
            if(i/width==0) v=0.f;
            if(i/width==1) v*=1.e-20f;
            if(i/width==2) v=(i%width==0?127.f:float(i%249)-123.5f);
            if(i/width==3) v=(i%width==0?-13.4375f:dist(rng));
            p->y[i]=roundbf(v);
        }
        reference(*p);
        if(!p->sref[1] || !p->qref[2*width]) return 2;
        for(int mode:{0,2}) {
            p->mode=mode;
            ICPU_RUN_KF(candidate,1,ptr(p));
            int qbad=0,sbad=0;
            for(int i=0;i<n*width;++i) qbad+=p->q[i]!=p->qref[i];
            for(int i=0;i<n;++i) sbad+=std::memcmp(&p->s[i],&p->sref[i],4)!=0;
            std::printf("T=%d mode=%d x8_changed=%d/%d scale_changed=%d/%d zero_q=%d/%d\n",
                        n,mode,qbad,n*width,sbad,n,int(p->q[0]),int(p->qref[0]));
            if(mode==2) total+=qbad+sbad;
        }
    }
    GmFree(p);
    return total?1:0;
}
