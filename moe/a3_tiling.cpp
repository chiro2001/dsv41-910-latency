// Query CANN's static CPU tiler with the installed Ascend910_9382 capacities.
// No runtime or device initialization is necessary.
#include "tiling/matrix/matmul_tiling.h"
#include <cstdio>
using namespace matmul_tiling;

int main() {
    PlatformInfo device{platform_ascendc::SocVersion::ASCEND910B, 524288, 131072, 196608, 65536, 65536};
    for (int k : {5120, 1152, 2304}) for (int bn : {128,256,384,512,576,640,768,1024}) for (int bm : {16}) {
        int n = k == 5120 ? 2304 : 5120;
        int bk = (65536/bn/64)*64;
        MatmulApiTiling api(device);
        api.SetAType(TPosition::GM, CubeFormat::ND, DataType::DT_INT4);
        api.SetBType(TPosition::GM, CubeFormat::NZ, DataType::DT_INT4);
        api.SetCType(TPosition::GM, CubeFormat::ND, DataType::DT_FLOAT16);
        api.SetBias(false);
        api.SetShape(bm, bn, k);
        api.SetFixSplit(bm, bn, bk);
        api.SetOrgShape(36, n, k);
        api.SetBufferSpace(-1, -1, -1);
        AscendC::tiling::TCubeTiling t{};
        if (api.GetTiling(t) == -1) {
            std::printf("Unsupported k=%d m=%d n=%d\n", k, bm, bn);
            continue;
        }
        std::printf("K=%d B=(%d,%d,%d) ", k, bm, bn, bk);
        const auto* data = reinterpret_cast<const int*>(&t);
        for (int i=0; i<33; ++i)
            std::printf("%d%s", data[i], i<32?",":"\n");
    }
}
