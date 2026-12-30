// The 18 W1 producers each write 256 channels. A token's SwiGLU and
// quantization need all columns, so only split across distinct experts.
template<int Flag>
__aicore__ inline void wait_up() {
    CrossCoreWaitFlag(Flag);
    CrossCoreSetFlag<0,PIPE_MTE3>(Flag+4);
    CrossCoreWaitFlag(Flag+4);
}

template<int Flag>
__aicore__ inline void publish_rows() {
    CrossCoreSetFlag<0,PIPE_MTE3>(Flag+2);
    CrossCoreWaitFlag(Flag+2);
    CrossCoreSetFlag<2,PIPE_MTE3>(Flag);
}

// Count rows from immutable routing masks. Never read a partially
// produced tag cache line while the second wave is still writing it.
__aicore__ inline void project_rows(down::Data& d, unsigned& row,
                                    uint64_t active, const uint64_t* masks) {
    while(active) {
        unsigned expert=__builtin_ctzll(active);
        active &= active-1;
        unsigned count=0;
#pragma unroll
        for(unsigned t=0; t<6; ++t) count+=(masks[t]>>expert)&1;
        unsigned next=active ? __builtin_ctzll(active) : 0xffffffffu;
        d.product<2304,5120,256,1152,192>(2*row,2*count,expert,GetBlockIdx()*256,0,next);
        row+=count;
    }
}

template<int Count, bool EarlyDown>
__global__ __aicore__ void expert_waves(
    GM_ADDR x, GM_ADDR labels, GM_ADDR w, GM_ADDR scale, GM_ADDR raw, GM_ADDR info,
    GM_ADDR bias, GM_ADDR scales, GM_ADDR out, GM_ADDR ts, GM_ADDR idx,
    GM_ADDR dw, GM_ADDR ds, GM_ADDR dy, uint32_t first) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    GlobalTensor<uint32_t> g;
    g.SetGlobalBuffer((__gm__ uint32_t*)labels);
    uint64_t mask=0, masks[6];
#pragma unroll
    for(int j=0;j<6;j++) {
        uint32_t lo=g.GetValue(36+2*j),hi=g.GetValue(37+2*j);
        masks[j]=lo|(uint64_t(hi)<<32);
        mask|=masks[j];
    }
    mask&=(1ull<<48)-1;
    uint64_t rest=mask;
#pragma unroll
    for(int i=0;i<Count;i++) rest&=rest-1;
    uint64_t early=mask^rest;
    if ASCEND_IS_AIC {
        Data d;
        d.init(x,labels,w,scale,raw);
        if(GetBlockIdx()<18) d.wave<5120,4608,256,1024,256,209>(early);
        CrossCoreSetFlag<2,PIPE_FIX>(2);
        if(GetBlockIdx()<18) d.wave<5120,4608,256,1024,256,209>(rest);
        d.end();
        CrossCoreSetFlag<2,PIPE_FIX>(3);
        TPipe pipe;
        down::Data proj;
        proj.init(pipe,out,info,dw,ds,dy);
        unsigned row=0;
        if constexpr(EarlyDown) {
            CrossCoreWaitFlag(8);
            project_rows(proj,row,early,masks);
            CrossCoreWaitFlag(9);
            project_rows(proj,row,rest,masks);
        } else {
            CrossCoreWaitFlag(9);
            project_rows(proj,row,mask,masks);
        }
        proj.end();
    } else {
        // All 40 lanes must participate even when no expert is active.
        const uint32_t id=GetBlockIdx();
        const uint32_t e=id<36 ? g.GetValue(id)-first : 48;
        const bool now=e>=48 || ((early>>(e&63))&1);
        wait_up<2>();
        if(now && id<36) pack_row(raw,info,bias,scales,out,ts,labels,idx,first);
        if constexpr(EarlyDown) publish_rows<8>();
        wait_up<3>();
        if(!now && id<36) pack_row(raw,info,bias,scales,out,ts,labels,idx,first);
        publish_rows<9>();
    }
}

extern "C" void launch_wave(void* stream, GM_ADDR x, GM_ADDR labels, GM_ADDR w, GM_ADDR scale, GM_ADDR raw, GM_ADDR info,
    GM_ADDR bias, GM_ADDR scales, GM_ADDR out, GM_ADDR ts, GM_ADDR idx, GM_ADDR dw, GM_ADDR ds, GM_ADDR dy,
    uint32_t first, int mode) {
 switch(mode){
 case 0:
    lx_e17_up<5120,4608,256,1024,256,209><<<18,nullptr,stream>>>(x,labels,w,scale,raw,0,first);
    lx_e15_pack<<<36,nullptr,stream>>>(raw,info,bias,scales,out,ts,labels,idx,first);
    down::lx_ep8_gemm<2304,5120,256,1152,192><<<20,nullptr,stream>>>(out,info,dw,ds,dy,36,48,0);
    break;
    case 1:expert_waves<2,false><<<20,nullptr,stream>>>(x,labels,w,scale,raw,info,bias,scales,out,ts,idx,dw,ds,dy,first);break;
    case 2:expert_waves<1,true><<<20,nullptr,stream>>>(x,labels,w,scale,raw,info,bias,scales,out,ts,idx,dw,ds,dy,first);break;
    case 3:expert_waves<2,true><<<20,nullptr,stream>>>(x,labels,w,scale,raw,info,bias,scales,out,ts,idx,dw,ds,dy,first);break;
    case 4:expert_waves<3,true><<<20,nullptr,stream>>>(x,labels,w,scale,raw,info,bias,scales,out,ts,idx,dw,ds,dy,first);break;
    case 5:expert_waves<4,true><<<20,nullptr,stream>>>(x,labels,w,scale,raw,info,bias,scales,out,ts,idx,dw,ds,dy,first);break;
 }}
