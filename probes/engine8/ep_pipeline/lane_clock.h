// Diagnostic builds only. One 128-byte record per participating logical lane.
// One writer per record, no cross-core barriers, read after stream completion.
struct LaneClock {
#ifdef EP_TRACE
    uint64_t ticks[16]={};
    __aicore__ inline void mark(int index) { ticks[index]=GetSystemCycle(); }
    __aicore__ inline void flush(GM_ADDR log, unsigned CubeCount=24) {
        unsigned lane=GetBlockIdx();
        if ASCEND_IS_AIV { lane+=CubeCount; }
        GlobalTensor<uint64_t> dst;
        dst.SetGlobalBuffer((__gm__ uint64_t*)(log+lane*128));
#pragma unroll
        for (unsigned i=0;i<16;i++) dst.SetValue(i,ticks[i]);
        __asm__ __volatile__("":::"memory");
        DataCacheCleanAndInvalid<uint64_t,CacheLine::SINGLE_CACHE_LINE,DcciDst::CACHELINE_OUT>(dst);
    }
#else
    __aicore__ inline void mark(int) {}
    __aicore__ inline void flush(GM_ADDR, unsigned=24) {}
#endif
};
