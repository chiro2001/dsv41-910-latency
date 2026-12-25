#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cmath>
#include <cstring>
#include <random>
#include "tikicpulib.h"
#include "cube.h"
#include "vector.h"

// The CANN op headers normally receive host-generated tiling fields. Here we
// assign the fixed shape directly. Each simulated core loops over all rows in
// succession to keep the CPU comparison serial.
#ifndef PIPELINE_TOKENS
#define PIPELINE_TOKENS 6
#endif
constexpr int T=PIPELINE_TOKENS, width=5120;
constexpr float NE=1.e-20f, HE=1.e-6f;
constexpr int WS1=20*2*16*1024, WS2=20*T*128, TMP=T*(K+OFF+width/2+8)+SQ_PARTS;
struct HcPreTilingData {
    int64_t bs=T,cubeBlockDimK=20,cubeCoreNum=20,cvLoopKSize=1024;
    int64_t d=width,dFactor=1024,dLoop=5,hasPreMix=1,hasPreOut=1,hcMix=24,hcMult=4,hcMultAlign=8;
    float hcEps=HE,normEps=NE;
    int64_t iterTimes=20,k=K,kL1Size=1024,mL1Size=16,multCoreSplitKSize=1024,multCoreSplitMSize=T;
    int64_t rowLoopOfFormerBlock=T,rowLoopOfTailBlock=T,rowOfFormerBlock=T,secondUsedCoreNum=1;
    int64_t stage1MFactor=T,stage2RowFactor=1,tailDFactor=1024,tailRowFactorOfFormerBlock=1,tailRowFactorOfTailBlock=1;
    int64_t prePostCoreNum=1,prePostRowFactor=1,prePostRowLoopOfFormerBlock=T,prePostRowLoopOfTailBlock=T;
    int64_t prePostRowOfFormerBlock=T,prePostTailRowFactorOfFormerBlock=1,prePostTailRowFactorOfTailBlock=1;
    int64_t sinkhornRowFactor=1,sinkhornRowLoopOfFormerBlock=T,sinkhornRowLoopOfTailBlock=T;
    int64_t sinkhornRowOfFormerBlock=T,sinkhornTailRowFactorOfFormerBlock=1,sinkhornTailRowFactorOfTailBlock=1,sinkhornUsedCoreNum=1;
};
struct HcPostTilingData {
    int64_t usedCoreNum=1,hcParam=4,dParam=width,batchOneCoreTail=T,batchOneCore=T;
    int64_t dOnceDealing=1024,dLastDealing=0,dSplitTime=5,frontCore=1;
};
struct RMSNormTilingData {
    uint64_t is_gemma=0,num_row=T,num_col=width,block_factor=T,row_factor=8,ub_factor=width;
    uint64_t rstd_size=256,num_col_align=width,reduce_mask=64,left_num=0;
    float epsilon=NE,avg_factor=1.f/width;
};
#include "hc_pre_m_k_split_core.h"
#include "hc_post_d_split.h"
#include "rms_norm.h"
#include "rms_norm_whole_reduce_sum.h"
struct alignas(512) Inputs {
    uint16_t x[T*width],r[T*K],gamma[width];
    float pre[T*4],post[T*4],comb[T*16],w[24*K],base[24],scale[8];
};
struct alignas(512) Outputs {
    uint16_t nr[T*K],raw[T*width],y[T*width];
    float pre[T*4],post[T*4],comb[T*16],rstd[T*8];
};
struct alignas(512) Work {
    Inputs args;
    Outputs orig,candidate;
    float native[TMP],custom[TMP];
    float workspace[WS1+WS2+SQ_PARTS];
    int norm,packed;
};
template<class V> uint8_t* ptr(V* p) { return reinterpret_cast<uint8_t*>(p); }
void run_orig_post(GM_ADDR a) {
    auto& z=*reinterpret_cast<Work*>(a); auto& x=z.args;
    TPipe pipe; HcPostTilingData p; HcPost::HcPostKernelDSplit<B,float,4> op;
    op.Init(ptr(x.x),ptr(x.r),ptr(x.post),ptr(x.comb),ptr(z.orig.nr),ptr(z.workspace),&p,&pipe);
    op.Process();
}
void run_custom_post(GM_ADDR a) {
    auto& z=*reinterpret_cast<Work*>(a); auto& x=z.args; auto& o=z.candidate;
    for(int b=0;b<T*5;++b) {
        post_collapse<false,true>(ptr(x.x),ptr(x.r),ptr(x.pre),ptr(x.post),ptr(x.comb),ptr(x.gamma),
            ptr(o.nr),ptr(o.raw),ptr(z.custom+T*OFF),NE,b);
        PipeBarrier<PIPE_ALL>();
    }
}
void run_orig_project(GM_ADDR a) {
    auto& z=*reinterpret_cast<Work*>(a);
    for(int b=0;b<20;++b) {
        original_cube(ptr(z.native),ptr(z.args.w),T,b);
        PipeBarrier<PIPE_ALL>();
    }
}
void run_custom_project(GM_ADDR a) {
    auto& z=*reinterpret_cast<Work*>(a);
    for(int b=0;b<20;++b) {
        load_cube_w(ptr(z.args.w+b*1024));
        if(z.packed==2) {
            preload_b(); PipeBarrier<PIPE_ALL>();
            project<512,true,1024,true,true>(ptr(z.custom),T,b);
        } else if(z.packed) project<512,true,1024,true>(ptr(z.custom),T,b);
        else project<512,true>(ptr(z.custom),T,b);
        PipeBarrier<PIPE_ALL>();
    }
}
void run_orig_pre(GM_ADDR a) {
    auto& z=*reinterpret_cast<Work*>(a); auto& x=z.args; auto& o=z.orig;
    TPipe pipe; HcPreTilingData p; HcPre::HcPreMembaseKSplitCorePart2<B,true> op;
    op.Init(ptr(o.nr),ptr(x.scale),ptr(x.base),ptr(o.raw),ptr(o.post),ptr(o.comb),ptr(x.pre),ptr(o.pre),
            ptr(z.workspace),&p,&pipe);
    op.Process();
}
void run_custom_pre(GM_ADDR a) {
    auto& z=*reinterpret_cast<Work*>(a); auto& x=z.args; auto& o=z.candidate;
    for(int b=0;b<T*3;++b) {
        finish(ptr(z.custom),ptr(x.scale),ptr(x.base),ptr(o.pre),ptr(o.post),ptr(o.comb),T,NE,HE,20,b,!z.packed,z.packed);
        PipeBarrier<PIPE_ALL>();
    }
}
void run_orig_rms(GM_ADDR a) {
    auto& z=*reinterpret_cast<Work*>(a); auto& o=z.orig;
    RMSNormTilingData p; RmsNorm::KernelRmsNorm<B,B> op;
    op.Init(ptr(o.raw),ptr(z.args.gamma),ptr(o.y),ptr(o.rstd),&p,ptr(z.workspace));
    op.Process();
}
void run_whole_rms(GM_ADDR a) {
    auto& z=*reinterpret_cast<Work*>(a); auto& o=z.orig;
    RMSNormTilingData p; p.row_factor=1;
    // TmSim rejects the whole-BF16 branch's final CAST_NONE instruction.
    // Use the same ComputeRstd path with inputs exactly expanded on the host.
    RmsNorm::KernelRmsNormWholeReduceSum<float,true> op;
    op.Init(ptr(z.workspace),ptr(z.workspace+T*width),ptr(z.workspace+(T+1)*width),ptr(o.rstd),&p);
    op.Process();
}
void run_custom_rms(GM_ADDR a) {
    auto& z=*reinterpret_cast<Work*>(a); auto& o=z.candidate;
    for(int t=0;t<T;++t) {
        normalize(ptr(o.raw),ptr(o.y),ptr(z.args.gamma),ptr(o.rstd),t,NE,z.norm);
        PipeBarrier<PIPE_ALL>();
    }
}
uint16_t make_bf16(float f) {
    uint32_t u; std::memcpy(&u,&f,4); return uint16_t((u+0x7fffu+((u>>16)&1))>>16);
}
float expand_bf16(uint16_t b) {
    uint32_t u=uint32_t(b)<<16; float f; std::memcpy(&f,&u,4); return f;
}
template<class S> int compare(const char* what, const S* x, const S* y, int n, int step=1) {
    int bad=0;
    double peak=0.;
    for(int i=0;i<n;++i) {
        if(std::memcmp(x+i,y+i*step,sizeof(S))) ++bad;
        peak=std::max(peak,std::abs(double(x[i])-double(y[i*step])));
    }
    std::printf("check %-12s differences=%d/%d peak=%.9g first=%.9g/%.9g\n",what,bad,n,peak,double(x[0]),double(y[0]));
    return bad;
}
int main(int argc,char** argv) {
    auto z=static_cast<Work*>(GmAlloc(sizeof(Work)));
    std::memset(z,0,sizeof(Work));
    z->packed=argc>2?std::atoi(argv[2]):0;
    std::mt19937 rng(argc>1?std::atoi(argv[1]):791);
    std::normal_distribution<float> dist(0.f,1.f);
    auto& x=z->args; auto& r=z->orig; auto& c=z->candidate;
    for(auto& v:x.x) v=make_bf16(dist(rng));
    for(auto& v:x.r) v=make_bf16(dist(rng));
    for(auto& v:x.gamma) v=make_bf16(.02f*dist(rng)+1.f);
    for(auto& v:x.w) v=dist(rng)*.00698f;
    for(auto& v:x.pre) v=.25f+.08f*dist(rng);
    for(auto& v:x.post) v=.5f+.15f*dist(rng);
    for(int i=0;i<T*16;++i) x.comb[i]=(i%16%5==0?.85f:.05f)+.015f*dist(rng);
    for(auto& v:x.base) v=.6f*dist(rng);
    x.scale[0]=.18f; x.scale[1]=.18f; x.scale[2]=.25f;
    int errors=0;
    SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(run_orig_post,1,ptr(z));
    ICPU_RUN_KF(run_custom_post,1,ptr(z));
    if(!r.nr[0] || !c.nr[0]) return 2;
    errors+=compare("post",r.nr,c.nr,T*K);
    for(int i=0;i<T*K;++i) z->native[T*OFF+i]=expand_bf16(r.nr[i]);
    errors+=compare("post_fp32",z->native+T*OFF,z->custom+T*OFF,T*K);
    SetKernelMode(KernelMode::AIC_MODE);
    ICPU_RUN_KF(run_orig_project,1,ptr(z));
    ICPU_RUN_KF(run_custom_project,1,ptr(z));
    if(!z->native[0] || !z->custom[0]) return 3;
    int ab=0,aa=0;
    for(int i=0;i<T*20;++i) {
        std::memcpy(z->workspace+WS1+128*i,z->native+32*i,24*4);
        for(int j=0;j<24;++j) ab+=z->native[32*i+j]!=z->custom[32*i+j];
        int k=sq_offset(T)+(i/T)*256+(i%T)*17;
        aa+=z->native[k]!=z->custom[z->packed?i*32+24+i%T:k];
    }
    std::memcpy(z->workspace+WS1+WS2,z->native+sq_offset(T),SQ_PARTS*4);
    std::printf("check XW differences=%d/%d XX differences=%d/%d\n",ab,T*20*24,aa,T*20);
    errors+=ab+aa;
    SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(run_orig_pre,1,ptr(z));
    ICPU_RUN_KF(run_custom_pre,1,ptr(z));
    if(!r.post[0] || !c.post[0] || !r.comb[0] || !c.comb[0]) return 4;
    errors+=compare("collapse",r.raw,c.raw,T*width);
    errors+=compare("new_pre",r.pre,c.pre,T*4);
    errors+=compare("new_post",r.post,c.post,T*4);
    errors+=compare("new_comb",r.comb,c.comb,T*16);
    for(int kind=0;kind<2;++kind) {
        std::memset(r.rstd,0,sizeof(r.rstd));
        std::memset(r.y,0,sizeof(r.y));
        if(!kind) ICPU_RUN_KF(run_orig_rms,1,ptr(z));
        else {
            for(int j=0;j<T*width;++j) z->workspace[j]=expand_bf16(r.raw[j]);
            for(int j=0;j<width;++j) z->workspace[T*width+j]=expand_bf16(x.gamma[j]);
            ICPU_RUN_KF(run_whole_rms,1,ptr(z));
            for(int j=0;j<T*width;++j) r.y[j]=make_bf16(z->workspace[(T+1)*width+j]);
        }
        if(!r.rstd[0] || !r.y[0]) return 5;
        int best=100000;
        for(int mode=0;mode<4;++mode) {
            z->norm=mode;
            std::memset(c.rstd,0,sizeof(c.rstd));
            std::memset(c.y,0,sizeof(c.y));
            ICPU_RUN_KF(run_custom_rms,1,ptr(z));
            std::printf("norm=%d reference=%s\n",mode,kind?"whole_fp32_inputs":"normal");
            int diff=compare("rstd",r.rstd,c.rstd,T,8);
            diff+=compare("y",r.y,c.y,T*width);
            best=std::min(diff,best);
        }
        errors+=best;
    }
    GmFree(z);
    return errors?1:0;
}
