// Ascend 910C. Fused path uses 20 Cube cores and 20 Vector cores.
// All operands are contiguous ND tensors.
// Use the incoming pre_mix after the BF16 post rounding point.
#include "kernel_operator.h"
using namespace AscendC;

namespace {
constexpr int H = 5120;
using B = bfloat16_t;

template <class T> __aicore__ inline GlobalTensor<T> gm(GM_ADDR p) {
    GlobalTensor<T> g;
    g.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(p));
    return g;
}
template <class T> __aicore__ inline LocalTensor<T> ub(uint32_t addr, uint32_t size) {
    return LocalTensor<T>(TPosition::VECCALC, addr, size);
}
template <HardEvent E> __aicore__ inline void fence() {
    SetFlag<E>(EVENT_ID0);
    WaitFlag<E>(EVENT_ID0);
}
__aicore__ inline void vbar() { PipeBarrier<PIPE_V>(); }

constexpr int K = 4 * H, MIX_K = 1024, MIX_P = 20, OFF = 20 * 32;
__aicore__ inline void load_cube_w(GM_ADDR W) {
    auto l1b = LocalTensor<float>(TPosition::B1, 131072, 32768);
    Nd2NzParams p{};
    p.ndNum = 1;
    p.nValue = 24;
    p.dValue = MIX_K;
    p.srcNdMatrixStride = 1;
    p.srcDValue = 4 * H;
    p.dstNzC0Stride = 32;
    p.dstNzNStride = 1;
    p.dstNzMatrixStride = 1;
    DataCopy(l1b, gm<float>(W)[GetBlockIdx() * MIX_K], p);
}
} // namespace
