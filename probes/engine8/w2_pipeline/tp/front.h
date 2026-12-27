#pragma once
#include "kernel_operator.h"
#include "a3_nibbles.h"
using namespace AscendC;
namespace w1_stage {
using S4 = int4b_t;
constexpr int K = 5120, N = 576, MAX_W = 192;
template <class T> __aicore__ inline GlobalTensor<T> gm(GM_ADDR p) {
    GlobalTensor<T> g;
    g.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(p));
    return g;
}

// Rotating wider stripe balances the nine NZ planes across four workers.
__aicore__ inline int split(int i, int lane, int mode) {
    int wide = (i / 2 + 2 * (i % 2)) % 4;
    return !(mode & 4) || lane == wide ? 3 : 2;
}
__aicore__ inline int col(int i, int lane, int mode) {
    int wide = (i / 2 + 2 * (i % 2)) % 4;
    return mode & 4 ? lane * 128 + (lane > wide ? 64 : 0) : lane * 192;
}
template <int CH, int BUFS>
__aicore__ inline void push(const LocalTensor<int8_t> &buf, const GlobalTensor<int8_t> &w,
                            const GlobalTensor<uint32_t> &ids, int task, int lane, int mode) {
    constexpr int parts = K / CH;
    int i = task / parts, part = task % parts;
    auto e = ids.GetValue(i);
    if (e >= 384)
        e = 0;
    auto src = w[(e * N + col(i, lane, mode)) * (K / 2) + part * CH * 32];
    if (!(mode & 1))
        src.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    uint16_t planes = split(i, lane, mode);
    DataCopy(buf[(task % BUFS) * CH * MAX_W / 2], src, DataCopyParams{planes, CH, K - CH, 0});
    SetFlag<HardEvent::MTE2_MTE1>(task % BUFS);
}
template <int CH, int BUFS, int VK>
__aicore__ inline void project(GM_ADDR x, GM_ADDR tags, GM_ADDR wt, GM_ADDR scale, GM_ADDR y, int mode,
                               int mark) {
    constexpr int parts = K / CH, total = parts * 6, bytes = CH * MAX_W / 2;
    static_assert(CH * parts == K && CH % VK == 0 && VK % 64 == 0 && K / VK % 2 == 0);
    static_assert(BUFS <= 8 && BUFS * bytes <= 458752 && VK * MAX_W <= 65536);
    int pid = GetBlockIdx(), token = (mode & 4) ? pid % 6 : pid / 3, lane = (mode & 4) ? pid / 6 : pid % 3;
    auto ids = gm<uint32_t>(tags)[token * 6];
    auto w = gm<int8_t>(wt);
    auto ax = LocalTensor<int8_t>(TPosition::A1, 0, 16 * K / 2);
    auto sw = LocalTensor<uint64_t>(TPosition::C1, 40960, 6 * MAX_W);
    auto wb = LocalTensor<int8_t>(TPosition::B1, 65536, BUFS * bytes);
    auto a = LocalTensor<S4>(TPosition::A2, 0, 16 * K);
    auto b = LocalTensor<S4>(TPosition::B2, 0, 2 * MAX_W * VK);
    auto co = LocalTensor<int32_t>(TPosition::CO1, 0, 2 * 16 * MAX_W);
    Nd2NzParams cp{1, 2, K / 2, 0, K / 2, 16, 1, 0};
    DataCopy(ax, gm<int8_t>(x)[token * K], cp);
    SetFlag<HardEvent::MTE2_MTE1>(0);
    WaitFlag<HardEvent::MTE2_MTE1>(0);
    LoadData2dParams la{0, K / 64, 1, 0, 0, false, 0};
    LoadData(a, ax.ReinterpretCast<S4>(), la);
    PipeBarrier<PIPE_MTE1>();
    push<CH, BUFS>(wb, w, ids, 0, lane, mode);
#pragma unroll
    for (int i = 0; i < 6; i++) {
        uint32_t e = ids.GetValue(i);
        if (e >= 384)
            e = 0;
        DataCopy(sw[i * MAX_W], gm<uint64_t>(scale)[e * N + col(i, lane, mode)], split(i, lane, mode) * 64);
    }
    SetFlag<HardEvent::MTE2_FIX>(0);
#pragma unroll
    for (int j = 1; j < BUFS; j++)
        push<CH, BUFS>(wb, w, ids, j, lane, mode);
    for (int i = 0; i < total; i++) {
        int slot = i % BUFS, task = i / parts, part = i % parts, side = task % 2;
        int W = split(task, lane, mode) * 64;
        auto dst = co[side * 16 * MAX_W];
        auto bx = wb.ReinterpretCast<S4>()[slot * CH * MAX_W];
        WaitFlag<HardEvent::MTE2_MTE1>(slot);
#pragma unroll
        for (int k = 0; k < CH; k += VK) {
            int mm = (i * (CH / VK) + k / VK) % 2;
            if (i * CH + k >= VK * 2)
                WaitFlag<HardEvent::M_MTE1>(mm);
            auto b0 = b[mm * MAX_W * VK];
            LoadData2dTransposeParams lb{0, static_cast<uint8_t>(W / 64), CH / 64, 3, 0, inc};
#pragma unroll
            for (int j = 0; j < VK; j += 64)
                LoadDataWithTranspose(b0[j * W], bx[(k + j) * 64], lb);
            SetFlag<HardEvent::MTE1_M>(mm);
            WaitFlag<HardEvent::MTE1_M>(mm);
            if (part == 0 && k == 0 && task >= 2)
                WaitFlag<HardEvent::FIX_M>(side);
            MmadParams p{};
            p.m = 2;
            p.n = W;
            p.k = VK;
            p.cmatrixInitVal = (part == 0 && k == 0);
            Mmad(dst, a[(part * CH + k) * 16], b0, p);
            if (i * CH + k + VK * 2 < total * CH)
                SetFlag<HardEvent::M_MTE1>(mm);
        }
        if (i + BUFS < total) {
            SetFlag<HardEvent::MTE1_MTE2>(slot);
            WaitFlag<HardEvent::MTE1_MTE2>(slot);
            push<CH, BUFS>(wb, w, ids, i + BUFS, lane, mode);
        }
        if (part == parts - 1) {
            SetFlag<HardEvent::M_FIX>(side);
            WaitFlag<HardEvent::M_FIX>(side);
            if (task == 0)
                WaitFlag<HardEvent::MTE2_FIX>(0);
            FixpipeParamsV220 fp{};
            fp.nSize = W;
            fp.mSize = 2;
            fp.srcStride = 16;
            fp.dstStride = N;
            fp.quantPre = QuantMode_t::VDEQF16;
            Fixpipe<half, int32_t, CFG_ROW_MAJOR>(
                gm<half>(y)[(token * 6 + task) * 2 * N + col(task, lane, mode)], dst, sw[task * MAX_W], fp);
            if (task == mark - 1)
                CrossCoreSetFlag<2, PIPE_FIX>(9);
            if (task < 4)
                SetFlag<HardEvent::FIX_M>(side);
        }
    }
}
} // namespace w1_stage
// Small-M vector stages. Keep the two signed nibbles and the FP16 cube
// boundary of the installed ModelSlim A8W4 per-channel path.

namespace act_stage {
constexpr uint32_t H = 5120;

template <HardEvent E> __aicore__ inline void sync_once() {
    SetFlag<E>(EVENT_ID0);
    WaitFlag<E>(EVENT_ID0);
}

template <typename T>
__aicore__ inline void store_one(const GlobalTensor<T> &dst, const LocalTensor<T> &src) {
    DataCopyExtParams params{1, sizeof(T), 0, 0, 0};
    DataCopyPad(dst, src, params);
}

__aicore__ inline void activate(GM_ADDR raw_addr, GM_ADDR info_addr, GM_ADDR bias_addr, GM_ADDR scales_addr,
                                GM_ADDR out_addr, GM_ADDR ts_addr, uint32_t row) {
    constexpr uint32_t n = 576, experts = 384;
    GlobalTensor<half> raw;
    GlobalTensor<uint32_t> info;
    GlobalTensor<float> bias, scales;
    raw.SetGlobalBuffer((__gm__ half *)raw_addr);
    info.SetGlobalBuffer((__gm__ uint32_t *)info_addr);
    bias.SetGlobalBuffer((__gm__ float *)bias_addr);
    scales.SetGlobalBuffer((__gm__ float *)scales_addr);
    LocalTensor<half> src(TPosition::VECCALC, 256, 2 * H);
    LocalTensor<float> offset(TPosition::VECCALC, 256 + 4 * H, H);
    LocalTensor<float> value(TPosition::VECCALC, 256 + 8 * H, 2 * H);
    DataCopy(src, raw[2 * row * n], 2 * n);
    uint32_t eid = info.GetValue(row);
    if (eid >= experts)
        return;
    DataCopy(offset, bias[eid * n], n);
    float scale = scales.GetValue(row / 6);
    sync_once<HardEvent::MTE2_V>();
    sync_once<HardEvent::S_V>();
    Cast(value, src, RoundMode::CAST_NONE, 2 * n);
    PipeBarrier<PIPE_V>();
    Muls(value, value, 16.0f, n);
    PipeBarrier<PIPE_V>();
    Add(value, value, value[n], n);
    PipeBarrier<PIPE_V>();
    Add(value, value, offset, n);
    PipeBarrier<PIPE_V>();
    Muls(value, value, scale, n);
    PipeBarrier<PIPE_V>();
    GlobalTensor<int8_t> result;
    GlobalTensor<float> ts;
    result.SetGlobalBuffer((__gm__ int8_t *)out_addr);
    ts.SetGlobalBuffer((__gm__ float *)ts_addr);
    constexpr uint32_t i = n / 2;
    LocalTensor<float> peak(TPosition::VECCALC, 0, 8);
    LocalTensor<float> scalar(TPosition::VECCALC, 32, 8);
    LocalTensor<float> act(TPosition::VECCALC, 256 + 16 * H, 2304);
    auto gate = value[0];
    auto up = value[i];
    Mins(up, up, 10.0f, i);
    PipeBarrier<PIPE_V>();
    Maxs(up, up, -10.0f, i);
    Mins(gate, gate, 10.0f, i);
    PipeBarrier<PIPE_V>();
    Muls(act, gate, -1.0f, i);
    PipeBarrier<PIPE_V>();
    Exp(act, act, i);
    PipeBarrier<PIPE_V>();
    Adds(act, act, 1.0f, i);
    PipeBarrier<PIPE_V>();
    Div(act, gate, act, i);
    PipeBarrier<PIPE_V>();
    Mul(act, up, act, i);
    PipeBarrier<PIPE_V>();
    Abs(offset, act, i);
    PipeBarrier<PIPE_V>();
    // Four full 64-element groups and the 32-element tail use no TPipe scratch.
    static_assert(i == 288);
    WholeReduceMax(peak, offset, 64, 4, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
    WholeReduceMax(peak[4], offset[256], 32, 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
    PipeBarrier<PIPE_V>();
    WholeReduceMax(peak, peak, 5, 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
    sync_once<HardEvent::V_S>();
    float s = peak.GetValue(0) / 127.0f;
    scalar.SetValue(0, s);
    sync_once<HardEvent::S_MTE3>();
    store_one(ts[row], scalar);
    sync_once<HardEvent::S_V>();
    Muls(act, act, s == 0.0f ? 0.0f : 1.0f / s, i);
    PipeBarrier<PIPE_V>();
    Cast(src, act, RoundMode::CAST_RINT, i);
    PipeBarrier<PIPE_V>();
    auto bytes = offset.ReinterpretCast<int8_t>();
    Cast(bytes, src, RoundMode::CAST_RINT, i);
    PipeBarrier<PIPE_V>();
    // 8 has two zero signed nibbles in this MSD representation.
    // W2 uses physical K=320 for both the packed input and the padded weights.
    Duplicate(bytes[288].ReinterpretCast<int16_t>(), static_cast<int16_t>(0x0808), 16);
    PipeBarrier<PIPE_V>();
    lx_split::split_row(bytes, result[row * 320], 320);
}
} // namespace act_stage
