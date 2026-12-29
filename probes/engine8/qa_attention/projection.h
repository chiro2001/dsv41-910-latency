#pragma once
#include "basic.h"
namespace {
constexpr int W = 96, G = 19, S = 1280, OUT = 1792;
// L1 0..128 KiB is held by mHC until the second panel has retired.
// QKV slots use 152..272, 272..392 and 392..512 KiB. The first half of slot 3
// uses 92..152 KiB after the final mHC B load. The second half
// reuses 152..212 KiB once the first QKV panel has retired.
__aicore__ inline LocalTensor<int8_t> slot(int p) {
    return LocalTensor<int8_t>(TPosition::B1, p == 3 ? 92 * 1024 : 152 * 1024 + 122880 * p, S * W);
}
__aicore__ inline void load_part(GM_ADDR b, int idx, int p) {
    auto src = gm<int8_t>(b)[(idx * H + p * S) * W];
    src.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    DataCopy(slot(p), src, S * W);
}

__aicore__ inline void tail_half(GM_ADDR b, int idx, int seg) {
    auto src = gm<int8_t>(b)[(idx * H + 3 * S + seg * S / 2) * W];
    src.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    DataCopy(slot(3)[seg * S * W / 2], src, S * W / 2);
}
constexpr int SQ_PARTS = 20 * 256;

__aicore__ inline int sq_offset(int n) { return n * (OFF + K); }
__aicore__ inline int raw_offset(int n) { return sq_offset(n) + SQ_PARTS; }
__aicore__ inline int stat_offset(int n) { return raw_offset(n) + n * (H / 2); }

// On split projections, the first 64 KiB tile does not depend on X.
// It can reach L0B while AIVs are still rounding post and collapse.
__aicore__ inline void preload_b() {
    auto l1b = LocalTensor<float>(TPosition::B1, 0, 32768);
    auto b = LocalTensor<float>(TPosition::B2, 0, 16384);
    LoadData2DParams ld{};
    ld.startIndex = 0;
    ld.repeatTimes = 128;
    ld.srcStride = 1;
    ld.dstGap = 0;
    fence<HardEvent::MTE2_MTE1>();
    LoadData(b, l1b, ld);
}

template <int STEPK, bool SEPARATE, int SQK = STEPK, bool PACK = false, bool PRELOAD = false>
__aicore__ inline void project(GM_ADDR TMP, int n, int bid = GetBlockIdx(), GM_ADDR qb = nullptr) {
    static_assert(512 % STEPK == 0 && 1024 % SQK == 0);
    auto l1a = LocalTensor<float>(TPosition::A1, 0, 16384);
    auto l1b = LocalTensor<float>(TPosition::B1, 0, 32768);
    auto a = LocalTensor<float>(TPosition::A2, 0, 16384);
    auto b = LocalTensor<float>(TPosition::B2, 0, 16384);
    auto c = LocalTensor<float>(TPosition::CO1, 0, 768);
    auto x = gm<float>(TMP)[n * OFF + bid * MIX_K];
    Nd2NzParams p{};
    p.ndNum = 1;
    p.nValue = n;
    p.dValue = MIX_K;
    p.srcNdMatrixStride = 1;
    p.srcDValue = K;
    p.dstNzC0Stride = 16;
    p.dstNzNStride = 1;
    p.dstNzMatrixStride = 1;
    DataCopy(l1a, x, p);
    if constexpr (!SEPARATE) {
        p.dstNzC0Stride = 32;
        DataCopy(l1b[24 * 8], x, p);
    }
    fence<HardEvent::MTE2_MTE1>();
    LoadData2DParams ld{};
    ld.startIndex = 0;
    ld.repeatTimes = 128;
    ld.srcStride = 1;
    ld.dstGap = 0;
    // The mHC input has arrived. Overlap the next two QKV loads with
    // the two HF32 panels and the separate FP32 sum of squares.
    if (bid < G) {
        load_part(qb, bid, 1);
        load_part(qb, bid, 2);
    }
    LoadData(a, l1a, ld);
    SetHF32TransMode(1);
    SetHF32Mode(1);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        if (i > 0)
            fence<HardEvent::M_MTE1>();
        if (!PRELOAD || i > 0)
            LoadData(b, l1b[i * 16384], ld);
        fence<HardEvent::MTE1_M>();
        for (int j = 0; j < 512; j += STEPK) {
            MmadParams mm;
            mm.m = 16;
            mm.n = SEPARATE ? 24 : 32;
            mm.k = STEPK;
            mm.cmatrixInitVal = (i == 0 && j == 0);
            mm.cmatrixSource = false;
            mm.unitFlag = 0;
            Mmad(c, a[i * 8192 + j * 16], b[j * 32], mm);
            if constexpr (STEPK < 512)
                PipeBarrier<PIPE_M>();
        }
    }
    SetHF32Mode(0);
    if constexpr (SEPARATE) {
        fence<HardEvent::M_MTE1>();
        fence<HardEvent::MTE1_MTE2>();
        if (bid < G)
            tail_half(qb, bid, 0);
        LoadData(b, l1a, ld);
        fence<HardEvent::MTE1_M>();
        for (int j = 0; j < MIX_K; j += SQK) {
            MmadParams mm;
            mm.m = 16;
            mm.n = 16;
            mm.k = SQK;
            mm.cmatrixInitVal = (j == 0);
            mm.cmatrixSource = false;
            mm.unitFlag = 0;
            Mmad(c[512], a[j * 16], b[j * 16], mm);
            if constexpr (SQK < 512)
                PipeBarrier<PIPE_M>();
        }
    }
    fence<HardEvent::M_FIX>();
    DataCopyCO12DstParams out{};
    out.nSize = SEPARATE ? 24 : 32;
    out.mSize = n;
    out.quantPre = QuantMode_t::NoQuant;
    out.nz2ndEn = true;
    out.dstStride = 32;
    out.srcStride = 16;
    out.unitFlag = 0;
    SetFixpipeNz2ndFlag(1, 1, 1);
    DataCopy(gm<float>(TMP)[bid * n * 32], c, out);
    if constexpr (SEPARATE) {
        if constexpr (PACK) {
            // Only rows/columns 0..5 are consumed. Keep the row stride at
            // 32, so the vector stage can reduce both projections at once.
            out.nSize = 8;
            DataCopy(gm<float>(TMP)[bid * n * 32 + 24], c[512], out);
        } else {
            out.mSize = n;
            out.nSize = 16;
            out.dstStride = 16;
            out.nz2ndEn = false;
            DataCopy(gm<float>(TMP)[sq_offset(n) + bid * 256], c[512], out);
        }
    }
}

} // namespace
namespace {
__aicore__ inline void packed_mhc(GM_ADDR w, int id) {
    auto dst = LocalTensor<float>(TPosition::B1, 0, 32768);
    // [20,128,24,8] in GM. Padding to 32 is generated only in L1.
    auto src = gm<float>(w)[id * 24576];
#if defined(LX_MHC_NO_L2)
    src.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
#endif
    DataCopy(dst, src, DataCopyParams{128, 24, 0, 8});
}
} // namespace
