// Included in qbfused. One Vector owns all eight heads of a single T6 row.
constexpr int TOKEN_N = 4096;

__aicore__ inline void prefetch_token(const Qa6FinishDesc &f, int row) {
    auto wb = ub<B>(0, TOKEN_N);
    auto sf = ub<float>(8192, 256);
    auto pair = ub<uint32_t>(9216, 64);
    auto sign = ub<float>(9472, 64);
    auto c = ub<float>(9728, 64);
    auto s = ub<float>(9984, 64);
    auto sc = ub<float>(49152, TOKEN_N);
    DataCopy(wb, gm<B>((GM_ADDR)(uintptr_t)f.wb), TOKEN_N);
    DataCopy(pair, gm<uint32_t>((GM_ADDR)(uintptr_t)f.lut), 64);
    DataCopy(sign, gm<float>((GM_ADDR)(uintptr_t)f.lut)[64], 64);
    DataCopy(c, gm<float>((GM_ADDR)(uintptr_t)f.cos)[f.cs * row], 64);
    DataCopy(s, gm<float>((GM_ADDR)(uintptr_t)f.sin)[f.ss * row], 64);
    sync1<HardEvent::MTE2_V>();
    Cast(sc, wb, RoundMode::CAST_NONE, TOKEN_N);
    Mul(s, s, sign, 64);

    // quantize(mode=4) leaves the FP32 scale at s[24] in this same UB.
    // Broadcast it before the subsequent yf cast reuses that space.
    auto local_scale = ub<float>(32768 + 24 * sizeof(float), 8);
    Brcb(sf[64], local_scale, 1, {1, 8});
    vb();
    Mul(sc, sc, sf[64], 64, TOKEN_N / 64, BinaryRepeatParams{1, 1, 0, 8, 8, 0});
    vb();
}

__aicore__ inline void finish_token(GM_ADDR raw, GM_ADDR dst, int row) {
    auto pair = ub<uint32_t>(9216, 64);
    auto c = ub<float>(9728, 64);
    auto s = ub<float>(9984, 64);
    auto xv = ub<float>(10240, 8 * 64);
    auto other = ub<float>(12288, 8 * 64);
    auto xr = ub<int32_t>(16384, TOKEN_N);
    auto yf = ub<float>(32768, TOKEN_N);
    auto sc = ub<float>(49152, TOKEN_N);
    auto yb = ub<B>(65536, TOKEN_N);
    DataCopy(xr, gm<int32_t>(raw)[row * TOKEN_N], TOKEN_N);
    sync1<HardEvent::MTE2_V>();
    Cast(yf, xr, RoundMode::CAST_NONE, TOKEN_N);
    vb();
    Mul(yf, yf, sc, TOKEN_N);
    vb();
    Cast(yb, yf, RoundMode::CAST_RINT, TOKEN_N);
    vb();
    // Preserve the BF16 rounding point before the interleaved rotation.
    Cast(xv, yb[448], RoundMode::CAST_NONE, 64, 8, UnaryRepeatParams{1, 1, 8, 32});
    vb();
    for (int h = 0; h < 8; ++h)
        Gather(other[h * 64], xv[h * 64], pair, static_cast<uint32_t>(0), 64);
    vb();
    Mul(other, other, s, 64, 8, BinaryRepeatParams{1, 1, 1, 8, 8, 0});
    Mul(xv, xv, c, 64, 8, BinaryRepeatParams{1, 1, 1, 8, 8, 0});
    vb();
    Add(xv, xv, other, 8 * 64);
    vb();
    Cast(yb[448], xv, RoundMode::CAST_RINT, 64, 8, UnaryRepeatParams{1, 1, 32, 8});
    sync1<HardEvent::V_MTE3>();
    DataCopy(gm<B>(dst)[row * TOKEN_N], yb, TOKEN_N);
    ResetMask();
}
