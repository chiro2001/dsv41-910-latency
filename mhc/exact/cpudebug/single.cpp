#include <cstdio>
#include <cmath>
#include <random>
#include <cstdint>
#include <cstring>
#include <vector>
#include "tikicpulib.h"
#include "cube.h"

constexpr int rows=6;
void projection_block(GM_ADDR temp, GM_ADDR w, GM_ADDR mode) {
    int p=*reinterpret_cast<int*>(mode);
    if(p!=7) load_cube_w(w);
    cube_dispatch(temp,w,rows,p);
    PipeBarrier<PIPE_ALL>();
}

int main() {
    SetKernelMode(KernelMode::AIC_MODE);
    auto w=static_cast<float*>(GmAlloc(24*K*4));
    auto temp=static_cast<float*>(GmAlloc((stat_offset(rows)+rows*8)*4));
    auto mode=static_cast<int*>(GmAlloc(32));
    std::mt19937 rng(523829);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    for(int i=0;i<24*K;++i) w[i]=dist(rng)*.0069f;
    for(int i=0;i<rows*K;++i) {
        union Bits { uint32_t u; float f; } z;
        z.f=dist(rng); z.u&=0xffff0000;
        temp[rows*OFF+i]=z.f;
    }
    std::vector<float> reference;
    for(int p: {7,0,1,2,3,4,5,6}) {
        *mode=p;
        std::fill(temp,temp+rows*OFF,0.0f);
        std::fill(temp+sq_offset(rows),temp+raw_offset(rows),0.0f);
        ICPU_RUN_KF(projection_block,1,(uint8_t*)temp,(uint8_t*)w,(uint8_t*)mode);
        std::vector<float> results;
        for(int row=0;row<rows;++row) {
            results.insert(results.end(),temp+32*row,temp+32*row+24);
            results.push_back(separate_square(p)?temp[sq_offset(rows)+17*row]:temp[32*row+24+row]);
        }
        if(reference.empty()) reference=results;
        int bad[2]={0,0};
        float peak[2]={0,0};
        for(size_t i=0;i<results.size();++i) {
            int k=(i%25)==24;
            if(results[i]!=reference[i]) {
                ++bad[k];
                peak[k]=std::max(peak[k],std::abs(results[i]-reference[i]));
            }
        }
        std::printf("projection=%d XW=(%.9g,%.9g) XX=%.9g bad=(%d,%d) peak=(%.9g,%.9g)\n",
            p,results[0],results[1],results[24],bad[0],bad[1],peak[0],peak[1]);
        if(!(results[24]>10.f) || results[0]==0.0f) return 2;
    }
    GmFree(w); GmFree(temp); GmFree(mode);
}
