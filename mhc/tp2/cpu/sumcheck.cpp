#include <cstdio>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include "tikicpulib.h"
#include "cube.h"
#include "vector.h"
struct HcPostTilingData {
    int64_t usedCoreNum=1,hcParam=4,dParam=5120,batchOneCoreTail=6,batchOneCore=6;
    int64_t dOnceDealing=1024,dLastDealing=0,dSplitTime=5,frontCore=1;
};
#include "hc_post_d_split.h"
constexpr int width=5120,T=6;
struct Packet {
    uint16_t pair[2*T*width],ref[T*width],actual[T*width];
    uint16_t r[T*K],ref_r[T*K],out[T*K],y[T*width];
    float pre[T*4],post[T*4],comb[T*16],xf[T*K];
    int n;
};
template<typename V> uint8_t* ptr(V *p) { return reinterpret_cast<uint8_t*>(p); }
uint16_t roundbf(float f) {
    uint32_t u; std::memcpy(&u,&f,4);
    return uint16_t((u+0x7fffu+((u>>16)&1))>>16);
}
float expandbf(uint16_t b) {
    uint32_t u=uint32_t(b)<<16;float v;std::memcpy(&v,&u,4);return v;
}
void combine(GM_ADDR packet) {
    auto& p=*reinterpret_cast<Packet*>(packet);
    for(int i=0;i<5*p.n;++i) {
        post_collapse<false,true>(ptr(p.pair),ptr(p.r),ptr(p.pre),ptr(p.post),ptr(p.comb),nullptr,
            ptr(p.out),ptr(p.y),ptr(p.xf),1e-20f,i,p.n,ptr(p.actual));
        PipeBarrier<PIPE_ALL>();
    }
}
void native(GM_ADDR packet) {
    auto& p=*reinterpret_cast<Packet*>(packet);
    TPipe pipe; HcPostTilingData t; t.batchOneCore=t.batchOneCoreTail=p.n;
    HcPost::HcPostKernelDSplit<B,float,4> op;
    op.Init(ptr(p.ref),ptr(p.r),ptr(p.post),ptr(p.comb),ptr(p.ref_r),ptr(p.xf),&t,&pipe);
    op.Process();
}
int main() {
    auto* p=static_cast<Packet*>(GmAlloc(sizeof(Packet)));
    SetKernelMode(KernelMode::AIV_MODE);
    std::mt19937 rng(331);
    std::normal_distribution<float> dist(0.f,1.f);
    int total=0;
    for(int n:{6,5}) {
        std::memset(p,0,sizeof(Packet));p->n=n;
        for(auto& t:p->r) t=roundbf(dist(rng));
        for(auto& t:p->post) t=.5f+.08f*dist(rng);
        for(auto& t:p->pre) t=.25f+.08f*dist(rng);
        for(auto& t:p->comb) t=.25f+.08f*dist(rng);
        for(int i=0;i<n*width;++i) {
            uint16_t a=roundbf(dist(rng)), b=roundbf(.7f*dist(rng));
            switch(i%32) {
                case 0:a=0x3f80;b=0x3b80;break; // exact midpoint, choose even
                case 1:a=0x3f81;b=0x3b80;break; // exact midpoint, choose odd+1
                case 2:a=0xbf80;b=0xbb80;break;
                case 3:a=0xbf81;b=0xbb80;break;
                case 4:b=a^0x8000u;break;
                case 5:a=roundbf(1.e-20f);b=roundbf(-1.1e-20f);break;
            }
            p->pair[i]=a; p->pair[n*width+i]=b; p->ref[i]=roundbf(expandbf(a)+expandbf(b));
        }
        ICPU_RUN_KF(native,1,ptr(p));
        ICPU_RUN_KF(combine,1,ptr(p));
        if(!p->actual[0] || !p->ref_r[0] || !p->out[0]) return 2;
        int bad=0,bad_r=0;
        for(int i=0;i<n*width;++i) bad+=p->ref[i]!=p->actual[i];
        for(int i=0;i<n*K;++i) bad_r+=p->ref_r[i]!=p->out[i];
        std::printf("T=%d sum_changed=%d/%d post_changed=%d/%d\n",n,bad,n*width,bad_r,n*K);
        total+=bad+bad_r;
    }
    GmFree(p);
    return total?1:0;
}
