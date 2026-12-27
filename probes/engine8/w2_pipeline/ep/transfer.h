// Included in the dummy two-rank variant of mHC's post_collapse.
// One vector lane owns 1024 values and two separate progress cache lines.
#pragma once
namespace {
__aicore__ inline void invalidate(GlobalTensor<int> a) {
    __asm__ __volatile__("":::"memory");
    DataCacheCleanAndInvalid<int,CacheLine::SINGLE_CACHE_LINE,DcciDst::CACHELINE_OUT>(a);
    __asm__ __volatile__("":::"memory");
}

__aicore__ inline bool wait_for(GlobalTensor<int> ready, int phase) {
    for(int i=0; i<60000; ++i) {
        invalidate(ready);
        if(ready.GetValue(0)==phase) return true;
    }
    return false;
}
}
