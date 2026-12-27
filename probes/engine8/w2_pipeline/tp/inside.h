#pragma once
#include "shared_act.h"
#include "w8_mm.h"
namespace inside {
using namespace AscendC;
struct W8 {
    GM_ADDR q;
    GM_ADDR sx;
    GM_ADDR up;
    GM_ADDR sw;
    GM_ADDR down;
    GM_ADDR sd;
    GM_ADDR raw;
    GM_ADDR raw2;
    GM_ADDR act;
    GM_ADDR scale;
    GM_ADDR out;
};
__aicore__ inline void sync_all() {
    PipeBarrier<PIPE_ALL>();
    SyncAll<false>();
}
template <int First, int Blocks> __aicore__ inline void up(const W8 &p, int id) {
    // Keep the native 32-column packing. The last round can be partial.
    if (id >= First && id < First + Blocks) {
        for (int j = id - First; j < 18; j += Blocks) {
            w8_mm::cube<5120, 576, 32, 1024, 1024>(p.q, p.up, p.raw, j * 32, 6, 1);
            PipeBarrier<PIPE_ALL>();
        }
    }
}
__aicore__ inline void activation(const W8 &p, int row) {
    w8_stage::activate8(p.raw, p.sw, p.sx, p.act, p.scale, row);
}
template <int First, int Blocks> __aicore__ inline void down(const W8 &p, int id) {
    static_assert(20 % Blocks == 0);
    int c = id;
    if ASCEND_IS_AIV {
        c = id / 2;
    }
    if (c >= First && c < First + Blocks) {
        for (int j = 0; j < 20 / Blocks; ++j) {
            int col = (j * Blocks + c - First) * 256;
            if ASCEND_IS_AIC {
                w8_mm::cube<288, 5120, 256, 96, 96>(p.act, p.down, p.raw2, col, 6, 1, j);
            } else {
                w8_mm::vector<256, false, false>(p.raw2, p.sd, p.scale, p.out, p.out, p.out, p.out, col, 6,
                                                 id % 2, 0, 0, j);
            }
            PipeBarrier<PIPE_ALL>();
        }
    }
}
template <int C> __aicore__ inline void solo(const W8 &p) {
    int id = GetBlockIdx();
    if ASCEND_IS_AIC {
        up<0, 18>(p, id);
    }
    sync_all();
    if ASCEND_IS_AIV {
        if (id < 6)
            activation(p, id);
    }
    sync_all();
    down<0, 20>(p, id);
}
} // namespace inside
