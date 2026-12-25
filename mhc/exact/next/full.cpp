// Reuse the installed-op CPU reference and the shape-specialized test packet.
#define main standalone_reference
#include "../cpudebug/pipeline.cpp"
#undef main
#include "schedule.h"

// Simulate two C/V groups. The physical workers loop over the complete 20
// K tiles, 5*T post tiles, T normalization rows and 3*T mixer tasks.
// This bounds host memory and avoids launching 60 CPU processes at once.
void mixed_pipeline(GM_ADDR packet) {
    auto& d=*reinterpret_cast<Work*>(packet);
    auto& x=d.args;
    auto& out=d.candidate;
    int hw=GetBlockIdx();
    if ASCEND_IS_AIC {
        load_cube_w(ptr(x.w));
        preload_b();
        MhSchedule::cube_await_post();
        for(int k=hw;k<20;k+=2) {
            if(k!=hw) {
                load_cube_w(ptr(x.w+(k-hw)*MIX_K));
                preload_b();
            }
            project<512,true,1024,true,true>(ptr(d.custom),T,k);
            PipeBarrier<PIPE_ALL>();
        }
        MhSchedule::cubes_publish();
    } else {
        for(int index=hw;index<5*T;index+=4) {
            post_collapse<false,true>(ptr(x.x),ptr(x.r),ptr(x.pre),ptr(x.post),ptr(x.comb),ptr(x.gamma),
                                     ptr(out.nr),ptr(out.raw),ptr(d.custom+T*OFF),NE,index);
            PipeBarrier<PIPE_ALL>();
        }
        if(hw>=2) prepare_gamma(ptr(x.gamma));
        MhSchedule::vectors_publish();
        if(hw<2) prepare_mixer(ptr(x.scale),ptr(x.base),hw/T);
        if(hw>=2) for(int t=hw-2;t<T;t+=2) {
            normalize(ptr(out.raw),ptr(out.y),ptr(x.gamma),ptr(out.rstd),t,NE,1,true);
            PipeBarrier<PIPE_ALL>();
        }
        MhSchedule::vector_await_partials();
        if(hw<2) for(int i=hw;i<T*3;i+=2) {
            if(i!=hw) prepare_mixer(ptr(x.scale),ptr(x.base),i/T);
            finish(ptr(d.custom),ptr(x.scale),ptr(x.base),ptr(out.pre),ptr(out.post),ptr(out.comb),
                   T,NE,HE,20,i,false,true,true);
            PipeBarrier<PIPE_ALL>();
        }
    }
    PipeBarrier<PIPE_ALL>();
}

int main(int argc,char** argv) {
    auto z=static_cast<Work*>(GmAlloc(sizeof(Work)));
    std::memset(z,0,sizeof(Work));
    std::mt19937 rng(argc>1?std::atoi(argv[1]):145);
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
    SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(run_orig_post,1,ptr(z));
    if(!r.nr[0]) return 2;
    for(int i=0;i<T*K;++i) z->native[T*OFF+i]=expand_bf16(r.nr[i]);
    SetKernelMode(KernelMode::AIC_MODE);
    ICPU_RUN_KF(run_orig_project,1,ptr(z));
    if(!z->native[0]) return 3;
    for(int i=0;i<T*20;++i)
        std::memcpy(z->workspace+WS1+i*128,z->native+i*32,24*4);
    std::memcpy(z->workspace+WS1+WS2,z->native+sq_offset(T),SQ_PARTS*4);
    SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(run_orig_pre,1,ptr(z));
    ICPU_RUN_KF(run_orig_rms,1,ptr(z));
    if(!r.post[0] || !r.comb[0] || !r.rstd[0] || !r.y[0]) return 4;
    SetKernelMode(KernelMode::MIX_MODE);
    ICPU_RUN_KF(mixed_pipeline,2,ptr(z));
    int ab=0,aa=0;
    for(int i=0;i<T*20;++i) {
        for(int j=0;j<24;++j) ab+=z->native[32*i+j]!=z->custom[32*i+j];
        int k=sq_offset(T)+(i/T)*256+(i%T)*17;
        aa+=z->native[k]!=z->custom[i*32+24+i%T];
    }
    std::printf("check XW differences=%d/%d XX differences=%d/%d\n",ab,T*20*24,aa,T*20);
    int errors=ab+aa;
    errors+=compare("post",r.nr,c.nr,T*K);
    errors+=compare("post_fp32",z->native+T*OFF,z->custom+T*OFF,T*K);
    errors+=compare("collapse",r.raw,c.raw,T*width);
    errors+=compare("new_pre",r.pre,c.pre,T*4);
    errors+=compare("new_post",r.post,c.post,T*4);
    errors+=compare("new_comb",r.comb,c.comb,T*16);
    errors+=compare("rstd",r.rstd,c.rstd,T,8);
    errors+=compare("y",r.y,c.y,T*width);
    std::printf("mixed reference T=%d logical_tiles=20 simulated_groups=2 differences=%d\n",T,errors);
    GmFree(z);
    return errors?1:0;
}
