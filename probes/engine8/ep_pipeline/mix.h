template<int Count, bool Wide>
__global__ __aicore__ void expert_waves(
    GM_ADDR x, GM_ADDR labels, GM_ADDR w, GM_ADDR scale, GM_ADDR raw, GM_ADDR info,
    GM_ADDR bias, GM_ADDR scales, GM_ADDR out, GM_ADDR ts, GM_ADDR idx,
    GM_ADDR dw, GM_ADDR ds, GM_ADDR dy, GM_ADDR sx,GM_ADDR sw,GM_ADDR sraw,GM_ADDR sws,GM_ADDR sxs,GM_ADDR smid,GM_ADDR sms,GM_ADDR sdw,GM_ADDR sdws,GM_ADDR sacc,GM_ADDR sy, GM_ADDR log, uint32_t first) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    LaneClock clock;
    clock.mark(0);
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
    for(int i=0;i<Count;i++) {
        uint64_t after=rest&(rest-1);
        if(i==0 || after!=0) rest=after;
    }
    uint64_t early=mask^rest;
    if ASCEND_IS_AIC {
        unsigned id=GetBlockIdx();
        clock.mark(1);
        Data d;
        if(id<18){
            d.init(x,labels,w,scale,raw);
            d.wave<5120,4608,256,1024,256,209>(early);
            CrossCoreSetFlag<2,PIPE_FIX>(2);
            clock.mark(2);
        } else {
            su::up<6,2,5,false>(sx,sw,sraw,(id-18)*96);
            CrossCoreSetFlag<2,PIPE_FIX>(2);
            clock.mark(2);
            if constexpr(Wide){
                PipeBarrier<PIPE_ALL>();
                d.init(x,labels,w,scale,raw);
            }
        }
        if constexpr(Wide) {
            d.wave<5120,4608,192,1024,256,209>(rest);
            d.end();
        }else if(id<18) {
            d.wave<5120,4608,256,1024,256,209>(rest);
            d.end();
        }
        CrossCoreSetFlag<2,PIPE_FIX>(3);
        clock.mark(3);
        if(id<20){
            TPipe pipe;
            down::Data proj;
            proj.init(pipe,out,info,dw,ds,dy);
            unsigned row=0;
            clock.mark(4);
            CrossCoreWaitFlag(8);
            clock.mark(5);
            project_rows(proj,row,early,masks,rest);
            clock.mark(6);
            CrossCoreWaitFlag(9);
            clock.mark(7);
            project_rows(proj,row,rest,masks);
            proj.end();
        } else {
            clock.mark(4);
            CrossCoreWaitFlag(8);
            clock.mark(5);
            if(id>=22)sd::compute<2,5,4>(smid,sdw,sacc,id-22);
            clock.mark(6);
            CrossCoreWaitFlag(9);
            clock.mark(7);
        }
    } else {
        // All 48 lanes must participate even when no expert is active.
        const uint32_t id=GetBlockIdx();
        const uint32_t e=id<36 ? g.GetValue(id)-first : 48;
        const bool now=e>=48 || ((early>>(e&63))&1);
        clock.mark(1);
        wait_up<2>(clock,2);
        if(now && id<36) pack_row(raw,info,bias,scales,out,ts,labels,idx,first);
        if(id>=36 && id<42)w8_stage::activate8(sraw,sws,sxs,smid,sms,id-36);
        publish_rows<8>(clock,4);
        clock.mark(6);
        wait_up<3>(clock,7);
        if(!now && id<36) pack_row(raw,info,bias,scales,out,ts,labels,idx,first);
        if constexpr(!Wide) {
            if(id>=44) sd::scale<2,5>(sacc,sdws,sms,sy,id/2-22,id%2,clock);
        }
        publish_rows<9>(clock,9);
        if constexpr(Wide) {
            if(id>=44) sd::scale<2,5>(sacc,sdws,sms,sy,id/2-22,id%2,clock);
        }
    }
    clock.mark(15);
    clock.flush(log);
}
