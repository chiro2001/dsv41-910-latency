#pragma once
#include "kernel_operator.h"

namespace gate_stage {
using namespace AscendC;
template<class T> __aicore__ inline GlobalTensor<T> gm(GM_ADDR p) {
    GlobalTensor<T> z;
    z.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(p));
    return z;
}

// C0..11 own one 32-column Gate stripe each. Read BF16 weights as
// [12,320,32,16] in the exact order packed by runner/boundary910.py.
// Callers publish logits only after all 12 FIX stores have retired.
__aicore__ inline void project(GM_ADDR x, GM_ADDR weight, GM_ADDR logits, int id) {
    using B = bfloat16_t;
    constexpr int T = 6, K = 5120, E = 384, W = 32, D = 512;
    constexpr int tile = 2 * D, base = 192 * 1024;
    static_assert(base + W * K * sizeof(B) == 512 * 1024);
    auto ax = LocalTensor<B>(TPosition::A1, 0, 16 * K);
    auto bw = LocalTensor<B>(TPosition::B1, base, W * K);
    auto a = LocalTensor<B>(TPosition::A2, 0, 2 * 16 * D);
    auto b = LocalTensor<B>(TPosition::B2, 0, 2 * W * D);
    auto c = LocalTensor<float>(TPosition::CO1, 0, 16 * W);
    Nd2NzParams px{1, T, K, 0, K, 16, 1, 0};
    DataCopy(ax, gm<B>(x), px);
    auto src = gm<B>(weight)[id * W * K];
    src.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    // Each 64 KiB transfer feeds two 512-wide MMADs. Keep the original
    // accumulation order while the remaining weights are still in flight.
    #pragma unroll
    for (int i = 0; i < K / tile; ++i) {
        DataCopy(bw[i * W * tile], src[i * W * tile], W * tile);
        SetFlag<HardEvent::MTE2_MTE1>(i);
    }
    LoadData2DParams la{}, lb{};
    la.repeatTimes = D / 16;
    la.srcStride = 1;
    lb.repeatTimes = W * D / 256;
    lb.srcStride = 1;
    for (int k = 0; k < K; k += D) {
        int slot = (k / D) & 1;
        if (!slot) WaitFlag<HardEvent::MTE2_MTE1>(k / tile);
        if (k >= 2 * D) WaitFlag<HardEvent::M_MTE1>(slot);
        LoadData(a[slot * 16 * D], ax[k * 16], la);
        LoadData(b[slot * W * D], bw[k * W], lb);
        SetFlag<HardEvent::MTE1_M>(slot);
        WaitFlag<HardEvent::MTE1_M>(slot);
        MmadParams mm{};
        mm.m = T;
        mm.n = W;
        mm.k = D;
        mm.cmatrixInitVal = k == 0;
        Mmad(c, a[slot * 16 * D], b[slot * W * D], mm);
        PipeBarrier<PIPE_M>();
        if (k + 2 * D < K) SetFlag<HardEvent::M_MTE1>(slot);
    }
    SetFlag<HardEvent::M_FIX>(0);
    WaitFlag<HardEvent::M_FIX>(0);
    FixpipeParamsV220 fp{};
    fp.nSize = W;
    fp.mSize = T;
    fp.srcStride = 16;
    fp.dstStride = E;
    fp.quantPre = QuantMode_t::NoQuant;
    Fixpipe<float, float, CFG_ROW_MAJOR>(gm<float>(logits)[id * W], c, fp);
}
} // namespace gate_stage
