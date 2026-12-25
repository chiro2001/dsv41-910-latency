#pragma once
#include "kernel_operator.h"

// Mode 0 synchronizes producers of the same type across active groups.
// Mode 2 passes readiness to the peer core(s) within one group.
// Keep these IDs separate from the built-in SyncAll flags 11 through 14.
namespace MhSchedule {
using namespace AscendC;
constexpr uint16_t kPostReady = 8, kPartialsReady = 9, kAllCubes = 4;
__aicore__ inline void vectors_publish() {
    // All 40 AIVs participate, including the ones with no post tile.
    SyncAll<true>();
    CrossCoreSetFlag<2,PIPE_MTE3>(kPostReady);
}
__aicore__ inline void cube_await_post() {
    CrossCoreWaitFlag(kPostReady);
}
__aicore__ inline void cubes_publish() {
    // FIX has issued both packed stores. First rendezvous on 20 Cubes,
    // then notify the two associated AIVs without waiting for RMSNorm.
    CrossCoreSetFlag<0,PIPE_FIX>(kAllCubes);
    CrossCoreWaitFlag(kAllCubes);
    CrossCoreSetFlag<2,PIPE_FIX>(kPartialsReady);
}
__aicore__ inline void vector_await_partials() {
    CrossCoreWaitFlag(kPartialsReady);
}
}
