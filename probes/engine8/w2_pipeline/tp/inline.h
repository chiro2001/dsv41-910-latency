#pragma once
#include "inside.h"
#include "gate_stage.h"
#include "route.h"

namespace inside {
struct Gate {
    GM_ADDR x;
    GM_ADDR weight;
    GM_ADDR logits;
    GM_ADDR bias;
};
template <int C>
__aicore__ inline void prelude(const W8 &p, const Gate &g, GM_ADDR ids, GM_ADDR scores, int id, bool route) {
    // Gate and shared W1 read independent input representations.
    if ASCEND_IS_AIC {
        if (route) {
            if (id < 12)
                gate_stage::project(g.x, g.weight, g.logits, id);
            else
                up<12, C - 12>(p, id);
        } else
            up<0, 18>(p, id);
    }
    sync_all();
    if ASCEND_IS_AIV {
        if (route && id < 6)
            dsv41_top6::row6(g.logits, g.bias, ids, scores, id);
        if (id >= 6 && id < 12)
            activation(p, id - 6);
    }
    sync_all();
}
template <int C>
__aicore__ inline void parallel(const W8 &p, GM_ADDR bits, GM_ADDR ids, GM_ADDR w1, GM_ADDR sw1, GM_ADDR raw1,
                                GM_ADDR bias1, GM_ADDR sx1, GM_ADDR mid, GM_ADDR sm, int id) {
    // C0..17 produce the 3 x 192 stripes of routed W1. C18.. and their
    // matching vector lanes own all 20 shared down-projection tiles.
    if ASCEND_IS_AIC {
        if (id < 18)
            w1_stage::project<1024, 4, 256>(bits, ids, w1, sw1, raw1, 0, 0);
    }
    down<18, C == 24 ? 5 : 2>(p, id);
    // All W8 per-tile signals have both consumers before any reuse.
    sync_all();
    if ASCEND_IS_AIV {
        if (id < 36)
            act_stage::activate(raw1, ids, bias1, sx1, mid, sm, id);
        PipeBarrier<PIPE_ALL>();
        SyncAll<true>();
        CrossCoreSetFlag<2, PIPE_MTE3>(5);
    }
}
// The variant with ready router inputs starts both W1s together. Only
// C18+ waits on 14 for the W8 activation. Flag 12 has every paired lane as
// a consumer. Flag 13 hands the routed stripes to V0..35. Flags 0..9 of W8
// down are local to C18+ and drained before the W2 and QA stages reuse them.
template <int C>
__aicore__ inline void overlap(const W8 &p, const Gate &g, GM_ADDR ids, GM_ADDR scores, GM_ADDR bits,
                               GM_ADDR w1, GM_ADDR sw1, GM_ADDR raw1, GM_ADDR bias1, GM_ADDR sx1, GM_ADDR mid,
                               GM_ADDR sm, int id, bool route) {
    if (route)
        prelude<C>(p, g, ids, scores, id, true);
    if ASCEND_IS_AIC {
        if (id < 18) {
            if (!route)
                CrossCoreSetFlag<2, PIPE_FIX>(12);
            w1_stage::project<1024, 4, 256>(bits, ids, w1, sw1, raw1, 0, 0);
            PipeBarrier<PIPE_ALL>();
            CrossCoreSetFlag<2, PIPE_FIX>(13);
        } else if (!route) {
            up<18, C - 18>(p, id);
            CrossCoreSetFlag<2, PIPE_FIX>(12);
            CrossCoreWaitFlag(14);
        }
    } else {
        if (!route) {
            CrossCoreWaitFlag(12);
            SyncAll<true>();
            if (id < 6)
                activation(p, id);
            PipeBarrier<PIPE_ALL>();
            SyncAll<true>();
            if (id >= 36)
                CrossCoreSetFlag<2, PIPE_MTE3>(14);
        }
        if (id < 36)
            CrossCoreWaitFlag(13);
    }
    down<18, C == 24 ? 5 : 2>(p, id);
    // Each Cube can reclaim its own L1 immediately. Only the vector group
    // must wait for all three stripes and shared tiles before activating.
    PipeBarrier<PIPE_ALL>();
    if ASCEND_IS_AIV {
        SyncAll<true>();
        if (id < 36)
            act_stage::activate(raw1, ids, bias1, sx1, mid, sm, id);
        PipeBarrier<PIPE_ALL>();
        SyncAll<true>();
        CrossCoreSetFlag<2, PIPE_MTE3>(5);
    }
}
} // namespace inside
template <int C>
__global__ __aicore__ void joint(PARAMS, GM_ADDR bits, GM_ADDR sx1, GM_ADDR w1, GM_ADDR sw1, GM_ADDR bias1,
                                 GM_ADDR raw1, inside::W8 p, inside::Gate g) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    int id = GetBlockIdx();
    int code = mode % 100;
    if (code == 13 || code == 14 || code == 17 || code == 18) {
        inside::overlap<C>(p, g, ids, scores, bits, w1, sw1, raw1, bias1, sx1, mid, sm, id, mode % 2 == 0);
    } else {
        inside::prelude<C>(p, g, ids, scores, id, mode % 2 == 0);
        inside::parallel<C>(p, bits, ids, w1, sw1, raw1, bias1, sx1, mid, sm, id);
    }
    const int tail = (mode >= 100 ? 100 : 0) + (C == 24 ? 72 : 62);
    paired_body<C>(INPUTS, tail, ROUTED, 96);
}

extern "C" void run_inline(void *st, int n, int rounds, int mode, uint8_t **a) {
    int code = mode % 100;
    if (n != 6 || rounds != 1 || mode < 0 || mode >= 200 || code < 11 || code > 18)
        return;
    inside::W8 p{a[38], a[39], a[40], a[41], a[42], a[43], a[44], a[45], a[46], a[47], a[28]};
    inside::Gate g{};
    if (code % 2 == 0)
        g = inside::Gate{a[48], a[49], a[50], a[51]};
    if (code >= 15)
        joint<24><<<24, nullptr, st>>>(PASS, a[32], a[33], a[34], a[35], a[36], a[37], p, g);
    else
        joint<20><<<20, nullptr, st>>>(PASS, a[32], a[33], a[34], a[35], a[36], a[37], p, g);
}
// Probe entries keep the same device functions as the single launch.
__global__ __aicore__ void apply8(GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR d, GM_ADDR e) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    // Exercise a non-unit incoming scale in the standalone regression test.
    AscendC::SetDeqScale(static_cast<half>(0.5f));
    w8_stage::activate8(a, b, c, d, e, AscendC::GetBlockIdx());
}
extern "C" void run_activation(void *st, uint8_t **p) {
    apply8<<<6, nullptr, st>>>(p[0], p[1], p[2], p[3], p[4]);
}
template <int C> __global__ __aicore__ void solo8(inside::W8 p) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    inside::solo<C>(p);
}
extern "C" void run_solo(void *st, int grid, uint8_t **p) {
    inside::W8 z = {p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8], p[9], p[10]};
    if (grid == 20)
        solo8<20><<<20, nullptr, st>>>(z);
    else if (grid == 24)
        solo8<24><<<24, nullptr, st>>>(z);
}
