// Poll local cache-line-separated generation markers. Never log IPC handles.
#pragma once
namespace {
__aicore__ inline void invalidate(GlobalTensor<int> a) {
    __asm__ __volatile__("":::"memory");
    DataCacheCleanAndInvalid<int,CacheLine::SINGLE_CACHE_LINE,DcciDst::CACHELINE_OUT>(a);
    __asm__ __volatile__("":::"memory");
}

__aicore__ inline bool wait_for(GlobalTensor<int> ready, int phase) {
    // Independent vLLM workers can enter the first graph at different
    // times. Keep the standalone probe's shorter polling bound.
#if defined(LX_FAST8_GRAPH) || defined(LX_DIRECT_GRAPH_POLL)
    constexpr int limit = 1200000;
#else
    constexpr int limit = 60000;
#endif
    for(int i=0; i<limit; ++i) {
        invalidate(ready);
        if(ready.GetValue(0)==phase) return true;
    }
    return false;
}
}
