// Included in the dummy two-rank variant of mHC's post_collapse.
// One vector lane owns one output tile and two separate progress cache lines.
#pragma once
namespace {
__aicore__ inline void invalidate(GlobalTensor<int> a) {
    __asm__ __volatile__("":::"memory");
    DataCacheCleanAndInvalid<int,CacheLine::SINGLE_CACHE_LINE,DcciDst::CACHELINE_OUT>(a);
    __asm__ __volatile__("":::"memory");
}

__aicore__ inline bool wait_for(GlobalTensor<int> ready, int phase) {
    // Normal case has one DCCI and data read. Only delayed arrivals read SYS_CNT.
    invalidate(ready);
    if(ready.GetValue(0)==phase) return true;
    const int64_t start=GetSystemCycle();
    for(int i=0; i<9600000; ++i) {
        invalidate(ready);
        const int other=ready.GetValue(0);
        if(other==phase) return true;
        if(other>phase || other<0) return false;
        if((i&255)==255 && GetSystemCycle()-start>12800000) break;
    }
    return false;
}
}
