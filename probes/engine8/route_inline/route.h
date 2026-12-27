#pragma once
#include "kernel_operator.h"
// FP32 T6 / 384 experts / k=6, sqrt-softplus, corrected choice, uncorrected mass.
// The same native Sort order is used even for all-equal scores and mixed ties.
namespace dsv41_top6 {
using namespace AscendC;
template <class T> __aicore__ inline GlobalTensor<T> gm(GM_ADDR p) {
    GlobalTensor<T> g;
    g.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(p));
    return g;
}
template <class T> __aicore__ inline LocalTensor<T> buf(unsigned bytes, unsigned count) {
    return LocalTensor<T>(TPosition::VECCALC, bytes, count);
}
template <HardEvent E> __aicore__ inline void edge() {
    SetFlag<E>(0);
    WaitFlag<E>(0);
}
__aicore__ inline void row6(GM_ADDR logits, GM_ADDR bias, GM_ADDR ids, GM_ADDR scores, unsigned row) {
    TPipe pipe;
    constexpr int E = 384, K = 6;
    auto x = buf<float>(0, E), b = buf<float>(2048, E), z = buf<float>(4096, E), key = buf<float>(6144, E);
    auto index = buf<int32_t>(8192, E);
    auto sorted = buf<float>(10240, 2 * E), scratch = buf<float>(14336, 4 * E);
    auto idx = buf<int32_t>(22528, 64), offsets = buf<int32_t>(23040, 64);
    auto chosen = buf<float>(23552, 64), sum = buf<float>(24064, 64), den = buf<float>(24576, 64);
    DataCopy(x, gm<float>(logits)[row * E], E);
    DataCopy(b, gm<float>(bias), E);
    ArithProgression(index, int32_t(0), int32_t(1), E);
    edge<HardEvent::MTE2_V>();
    Exp(z, x, E);
    PipeBarrier<PIPE_V>();
    Adds(z, z, 1.0f, E);
    PipeBarrier<PIPE_V>();
    Ln(z, z, E);
    PipeBarrier<PIPE_V>();
    Sqrt(z, z, E);
    PipeBarrier<PIPE_V>();
    Add(key, z, b, E);
    PipeBarrier<PIPE_V>();
    Sort<float, true>(sorted, key, index.ReinterpretCast<uint32_t>(), scratch, E / 32);
    PipeBarrier<PIPE_V>();
    GatherMaskParams mask{};
    mask.repeatTimes = 1;
    mask.src0BlockStride = 1;
    mask.src0RepeatStride = 8;
    mask.src1RepeatStride = 0;
    uint64_t n = 0;
    GatherMask(idx, sorted.ReinterpretCast<int32_t>(), uint8_t(2), false, uint32_t(0), mask, n);
    PipeBarrier<PIPE_V>();
    Muls(offsets, idx, int32_t(sizeof(float)), K);
    PipeBarrier<PIPE_V>();
    Gather(chosen, z, offsets.ReinterpretCast<uint32_t>(), uint32_t(0), K);
    PipeBarrier<PIPE_V>();
    ReduceSum(sum, chosen, scratch, K);
    edge<HardEvent::V_S>();
    float norm = sum.GetValue(0) + 1.0e-20f;
    edge<HardEvent::S_V>();
    Duplicate(den, norm, K);
    PipeBarrier<PIPE_V>();
    Div(chosen, chosen, den, K);
    PipeBarrier<PIPE_V>();
    Muls(chosen, chosen, 1.5f, K);
    edge<HardEvent::V_MTE3>();
    DataCopyExtParams cp{1, 24, 0, 0, 0};
    DataCopyPad(gm<int32_t>(ids)[row * K], idx, cp);
    DataCopyPad(gm<float>(scores)[row * K], chosen, cp);
    PipeBarrier<PIPE_ALL>();
}
__aicore__ inline void pick(GM_ADDR logits, GM_ADDR bias, GM_ADDR ids, GM_ADDR scores, unsigned mode) {
    const int id = GetBlockIdx();
    if (mode == 1) {
        PipeBarrier<PIPE_ALL>();
        SyncAll<false>();
        if ASCEND_IS_AIV {
            if (id >= 18 && id < 24)
                row6(logits, bias, ids, scores, id - 18);
        }
    } else {
        // 12 stripes of logits. FIX completion on all AICs precedes paired handoff
        // from C9..11 to V18..23. Other vector lanes may still be in Gate post.
        if ASCEND_IS_AIC {
            CrossCoreSetFlag<0, PIPE_FIX>(10);
            CrossCoreWaitFlag(10);
            if (id >= 9 && id < 12)
                CrossCoreSetFlag<2, PIPE_FIX>(6);
        } else if (id >= 18 && id < 24) {
            PipeBarrier<PIPE_ALL>();
            CrossCoreWaitFlag(6);
            row6(logits, bias, ids, scores, id - 18);
        }
    }
}
} // namespace dsv41_top6
