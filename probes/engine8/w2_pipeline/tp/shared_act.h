#pragma once
#include "kernel_operator.h"
namespace w8_stage {
using namespace AscendC;
template <typename T> __aicore__ inline GlobalTensor<T> gm8(GM_ADDR p) {
    GlobalTensor<T> g;
    g.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(p));
    return g;
}
template <HardEvent E> __aicore__ inline void fence8() {
    SetFlag<E>(0);
    WaitFlag<E>(0);
}
__aicore__ inline void activate8(GM_ADDR raw, GM_ADDR ws, GM_ADDR sx, GM_ADDR out, GM_ADDR scale, int row) {
    constexpr int N = 288;
    LocalTensor<int32_t> src(TPosition::VECCALC, 0, 2 * N);
    LocalTensor<float> wt(TPosition::VECCALC, 4096, 2 * N);
    LocalTensor<float> value(TPosition::VECCALC, 8192, 2 * N);
    LocalTensor<float> act(TPosition::VECCALC, 12288, N);
    LocalTensor<float> peak(TPosition::VECCALC, 15360, 8);
    LocalTensor<float> scalar(TPosition::VECCALC, 15424, 8);
    DataCopy(src, gm8<int32_t>(raw)[row * 2 * N], 2 * N);
    DataCopy(wt, gm8<float>(ws), 2 * N);
    const float x = gm8<float>(sx).GetValue(row);
    fence8<HardEvent::MTE2_V>();
    fence8<HardEvent::S_V>();
    Cast(value, src, RoundMode::CAST_NONE, 2 * N);
    PipeBarrier<PIPE_V>();
    Mul(value, value, wt, 2 * N);
    PipeBarrier<PIPE_V>();
    Muls(value, value, x, 2 * N);
    PipeBarrier<PIPE_V>();
    // vLLM-Ascend's custom_transformer OPP consumes two contiguous halves.
    // An unbootstrapped process can resolve an interleaved operator instead.
    auto gate = value[0];
    auto up = value[N];
    Mins(up, up, 10.0f, N);
    Mins(gate, gate, 10.0f, N);
    PipeBarrier<PIPE_V>();
    Maxs(up, up, -10.0f, N);
    Muls(act, gate, -1.0f, N);
    PipeBarrier<PIPE_V>();
    Exp(act, act, N);
    PipeBarrier<PIPE_V>();
    Adds(act, act, 1.0f, N);
    PipeBarrier<PIPE_V>();
    Div(act, gate, act, N);
    PipeBarrier<PIPE_V>();
    Mul(act, act, up, N);
    PipeBarrier<PIPE_V>();
    Abs(wt, act, N);
    PipeBarrier<PIPE_V>();
    WholeReduceMax(peak, wt, 64, 4, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
    WholeReduceMax(peak[4], wt[256], 32, 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
    PipeBarrier<PIPE_V>();
    WholeReduceMax(peak, peak, 5, 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
    fence8<HardEvent::V_S>();
    // Preserve the vendor FP32 multiply and vector division, including zero rows.
    float s = peak.GetValue(0) * (1.0f / 127.0f);
    scalar.SetValue(0, s);
    fence8<HardEvent::S_MTE3>();
    DataCopyPad(gm8<float>(scale)[row], scalar, DataCopyExtParams{1, 4, 0, 0, 0});
    fence8<HardEvent::S_V>();
    Duplicate(wt, s, N);
    PipeBarrier<PIPE_V>();
    Div(act, act, wt, N);
    PipeBarrier<PIPE_V>();
    auto rounded = src;
    auto halfs = wt.ReinterpretCast<half>();
    auto bytes = value.ReinterpretCast<int8_t>();
    Cast(rounded, act, RoundMode::CAST_RINT, N);
    PipeBarrier<PIPE_V>();
    // INT32 -> FP16 uses the lane's DEQSCALE on dav-2201.
    // The row has already been quantized. Never inherit an earlier scale.
    SetDeqScale(static_cast<half>(1.0f));
    Cast(halfs, rounded, RoundMode::CAST_ROUND, N);
    PipeBarrier<PIPE_V>();
    Cast(bytes, halfs, RoundMode::CAST_TRUNC, N);
    fence8<HardEvent::V_MTE3>();
    DataCopy(gm8<int8_t>(out)[row * N], bytes, N);
}
} // namespace w8_stage
