namespace {

constexpr float NE = 1.e-20f, HE = 1.e-6f;
__aicore__ inline void barrier() {
    PipeBarrier<PIPE_ALL>();
    SyncAll<false>();
}

__aicore__ inline void load_qb_panels(GM_ADDR p, int id, int panel, int count) {
    constexpr int Block = 256 * 256;
    auto bank =
        LocalTensor<int8_t>(TPosition::B1, (panel == 4 ? 192 * 1024 : 256 * 1024 + panel * Block), count * Block);
    auto weight = gm<int8_t>(p)[(5 * id + panel) * Block];
    weight.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    DataCopy(bank, weight, Block * count);
}
__aicore__ inline void qkv(GM_ADDR q, GM_ADDR b, GM_ADDR out, int idx, int n, bool early, GM_ADDR qb) {
    auto ax = LocalTensor<int8_t>(TPosition::A1, 0, 16 * H);
    auto a = LocalTensor<int8_t>(TPosition::A2, 0, 16 * S);
    auto w = LocalTensor<int8_t>(TPosition::B2, 0, W * S / 2);
    // Use disjoint accumulator storage from mHC (0..3072).
    auto c = LocalTensor<int32_t>(TPosition::CO1, 4096, 16 * W);
    Nd2NzParams cp{1, static_cast<uint16_t>(n), H, 0, H, 16, 1, 0};
    DataCopy(ax, gm<int8_t>(q), cp);
    // The first B tile was loaded after the final XX^T matrix read.
    PipeBarrier<PIPE_MTE1>();
    if (!early)
        load_part(b, idx, 0);
    fence<HardEvent::MTE2_MTE1>();
    LoadData2DParams ld{};
    ld.srcStride = 1;
    // K=320 ping-pong buffers. Reload p3 only when MTE1 is done with p0.
    constexpr int T = 320;
#pragma unroll 4
    for (int j = 0; j < H / T; j++) {
        int tile = j / 4, off = (j % 4) * T, lane = j % 2;
        if (j >= 2)
            WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(lane));
        if (j == 12)
            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
        ld.repeatTimes = T / 32;
        LoadData(a[lane * 16 * T], ax[j * 16 * T], ld);
        ld.repeatTimes = W * T / 512;
        if (j >= 2)
            LoadData(w[lane * W * T], slot(tile)[off * W], ld);
        // P3b writes 152..212 KiB, which is exactly the first
        // 60 KiB of p0. Both relevant K=320 reads retired at j=1.
        if (j == 1) {
            fence<HardEvent::MTE1_MTE2>();
            tail_half(b, idx, 1);
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
        }
        if (j == 7 && idx < 16) {
            fence<HardEvent::MTE1_MTE2>();
            load_qb_panels(qb, idx, 0, 2);
        }
        if (j == 11 && idx < 16) {
            fence<HardEvent::MTE1_MTE2>();
            load_qb_panels(qb, idx, 2, 2);
        }
        fence<HardEvent::MTE1_M>();
        MmadParams mm{};
        mm.m = n;
        mm.n = W;
        mm.k = T;
        mm.cmatrixInitVal = (j == 0);
        Mmad(c, a[lane * 16 * T], w[lane * W * T], mm);
        if (j + 1 < H / T)
            PipeBarrier<PIPE_M>();
        if (j < 14)
            SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(lane));
    }

    fence<HardEvent::M_FIX>();
    FixpipeParamsV220 fp{};
    fp.nSize = idx == G - 1 ? 64 : W;
    fp.mSize = n;
    fp.srcStride = 16;
    fp.dstStride = OUT;
    fp.quantPre = QuantMode_t::NoQuant;
    Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(gm<int32_t>(out)[idx * W], c, fp);
}
} // namespace
