// Diagnostic-only records, 24 merge lanes followed by 20 Cube and 20 Vector lanes.
struct EdgeClock {
    uint64_t z[16]={};
    __aicore__ inline void mark(int index) { z[index]=GetSystemCycle(); }
    __aicore__ inline void flush(GM_ADDR ring, unsigned lane) {
        GlobalTensor<uint64_t> head, dst;
        head.SetGlobalBuffer((__gm__ uint64_t*)(ring+lane*128));
        DataCacheCleanAndInvalid<uint64_t,CacheLine::SINGLE_CACHE_LINE,DcciDst::CACHELINE_OUT>(head);
        __asm__ __volatile__("":::"memory");
        uint64_t epoch=head.GetValue(0);
        dst.SetGlobalBuffer((__gm__ uint64_t*)(ring+((1+(epoch&63))*64+lane)*128));
        z[0]=epoch+1;
#pragma unroll
        for(int i=0;i<16;i++) dst.SetValue(i,z[i]);
        head.SetValue(0,epoch+1);
        __asm__ __volatile__("":::"memory");
        DataCacheCleanAndInvalid<uint64_t,CacheLine::SINGLE_CACHE_LINE,DcciDst::CACHELINE_OUT>(dst);
        DataCacheCleanAndInvalid<uint64_t,CacheLine::SINGLE_CACHE_LINE,DcciDst::CACHELINE_OUT>(head);
    }
};
