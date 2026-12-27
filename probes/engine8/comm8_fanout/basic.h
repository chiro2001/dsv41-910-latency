// Ascend 910C, fixed six-row reduction probe, vector cores only.
#include "kernel_operator.h"
using namespace AscendC;

namespace {
constexpr int H = 5120;
using B = bfloat16_t;

template<class T>
__aicore__ inline GlobalTensor<T> gm(GM_ADDR p) {
    GlobalTensor<T> g;
    g.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(p));
    return g;
}
template<class T>
__aicore__ inline LocalTensor<T> ub(uint32_t addr, uint32_t size) {
    return LocalTensor<T>(TPosition::VECCALC, addr, size);
}
template<HardEvent E>
__aicore__ inline void fence() {
    SetFlag<E>(EVENT_ID0);
    WaitFlag<E>(EVENT_ID0);
}
__aicore__ inline void vbar() { PipeBarrier<PIPE_V>(); }

}
