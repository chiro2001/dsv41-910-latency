namespace {
template <bool NORMALIZE, bool STORE_XF, int D>
__aicore__ inline void post_collapse(GM_ADDR X, GM_ADDR R, GM_ADDR PRE, GM_ADDR POST, GM_ADDR COMB, GM_ADDR GAMMA,
                                     GM_ADDR NEXT, GM_ADDR Y, GM_ADDR TMP, float eps, int block = GetBlockIdx()) {
    // Two equal-width tiles followed by a shorter aligned tile.
    constexpr int S = 3;
    const uint32_t idx = block, t = idx / S, lane = idx % S;
    const uint32_t off = lane == 2 ? 3392 : lane * 1728;
    const uint32_t xo = t * H + off, ro = t * 4 * H + off;
    const uint16_t owned = lane == 1 ? 1664 : 1728;
    const BinaryRepeatParams bc{1, 1, 0, 8, 8, 0};
    const DataCopyParams rows{4, D / 16, (H - D) / 16, 0};
    const DataCopyParams rows_out{4, static_cast<uint16_t>(owned / 16), static_cast<uint16_t>((D - owned) / 16),
                                  static_cast<uint16_t>((H - owned) / 16)};
    auto coeff = ub<float>(141312, 32);
    auto scale = ub<float>(256, 256);
    auto raw = ub<B>(118784, 6 * D);
    auto xf = ub<float>(16384, 6 * D);
    auto dst = ub<float>(61440, 4 * D);
    auto p = ub<float>(90112, 4 * D);
    auto newr = ub<B>(143360, 4 * D);
    auto yf = ub<float>(159744, D);
    auto yb = ub<B>(167936, D);
    auto sq = ub<float>(176128, D);
    auto rm = ub<float>(184320, 128);

    // Coefficients and residual were fetched while merging expert outputs.
    static_assert(!NORMALIZE);
    Brcb(scale, coeff, 4, {1, 8});
    Cast(xf, raw, RoundMode::CAST_NONE, (NORMALIZE ? 6 : 5) * D);
    vbar();
#pragma unroll
    for (int j = 0; j < 4; ++j)
        Mul(dst[j * D], xf, scale[(8 + j) * 8], 64, D / 64, bc);
// The stock A3 HcPost adds the residual paths after multiplying x by post.
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j)
            Mul(p[j * D], xf[(i + 1) * D], scale[(16 + 4 * i + j) * 8], 64, D / 64, bc);
        vbar();
        Add(dst, dst, p, 4 * D);
        vbar();
    }
    Cast(newr, dst, RoundMode::CAST_RINT, 4 * D);
    fence<HardEvent::V_MTE3>();
    DataCopy(gm<B>(NEXT)[ro], newr, rows_out);
    vbar();
    Cast(dst, newr, RoundMode::CAST_NONE, 4 * D);
    vbar();
    if constexpr (STORE_XF) {
        fence<HardEvent::V_MTE3>();
        DataCopy(gm<float>(TMP)[ro], dst,
                 DataCopyParams{4, static_cast<uint16_t>(owned / 8), static_cast<uint16_t>((D - owned) / 8),
                                static_cast<uint16_t>((H - owned) / 8)});
    }
    // Publish TMP after rounding the new residual. The same AIV
    // continues forming Y while all projection cores join on flag 5.
    CrossCoreSetFlag<2, PIPE_MTE3>(6);
    Mul(yf, dst, scale, 64, D / 64, bc);
#pragma unroll
    for (int i = 1; i < 4; ++i) {
        vbar();
        MulAddDst(yf, dst[i * D], scale[i * 8], static_cast<uint64_t>(64), D / 64, bc);
    }
    vbar();
    Cast(yb, yf, RoundMode::CAST_RINT, D);
    if constexpr (NORMALIZE) {
        // HcPre returns BF16. Preserve this rounding before RMSNorm.
        vbar();
        Cast(yf, yb, RoundMode::CAST_NONE, D);
        vbar();
        Mul(sq, yf, yf, D);
        vbar();
        WholeReduceSum(rm, sq, 64, D / 64, 1, 1, 8);
        vbar();
        WholeReduceSum(rm[32], rm, D / 64, 1, 1, 1, 1);
        vbar();
        Brcb(rm[64], rm[32], 1, {1, 8});
        fence<HardEvent::V_MTE3>();
        DataCopy(gm<float>(TMP)[idx * 8], rm[64], 8);
        PipeBarrier<PIPE_ALL>();
        SyncAll();
        DataCopy(rm, gm<float>(TMP)[t * S * 8], S * 8);
        fence<HardEvent::MTE2_V>();
        Add(rm[48], rm, rm[16], 16);
        vbar();
        Add(rm[64], rm[48], rm[56], 8);
        vbar();
        Add(rm[64], rm[64], rm[32], 8);
        vbar();
        Muls(rm[64], rm[64], 1.0f / H, 8);
        vbar();
        Adds(rm[64], rm[64], eps, 8);
        Duplicate(rm[72], 1.0f, 8);
        vbar();
        Sqrt(rm[64], rm[64], 8);
        vbar();
        Div(rm[64], rm[72], rm[64], 8);
        vbar();
        Mul(yf, yf, rm[64], 64, D / 64, bc);
        vbar();
        Mul(yf, yf, xf[5 * D], D);
        vbar();
        Cast(yb, yf, RoundMode::CAST_RINT, D);
    }
    fence<HardEvent::V_MTE3>();
    DataCopy(gm<B>(Y)[xo], yb, owned);
}
__aicore__ inline void col_norm(LocalTensor<float> m, LocalTensor<float> a, float eps) {
    Add(a[16], m, m[8], 8);
    vbar();
    Add(a[16], a[16], m[16], 8);
    vbar();
    Add(a[16], a[16], m[24], 8);
    vbar();
    Adds(a[16], a[16], eps, 8);
    vbar();
    Div(m, m, a[16], 32, 1, BinaryRepeatParams{1, 1, 0, 8, 8, 0});
    vbar();
}
template <bool First> __aicore__ inline void row_norm(LocalTensor<float> m, LocalTensor<float> a, float eps) {
    WholeReduceSum(a, m, 4, 4, 1, 1, 1);
    vbar();
    if constexpr (!First) {
        Adds(a, a, eps, 4);
        vbar();
    }
    Brcb(a[32], a, 1, {1, 8});
    vbar();
    Div(m, m, a[32], 32);
    vbar();
    if constexpr (First) {
        Adds(m, m, eps, 32);
        vbar();
    }
}
} // namespace
