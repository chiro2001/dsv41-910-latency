#include <cstdio>
#include <cstdint>
#include <cstring>
#include "tikicpulib.h"
#include "cube.h"
#include "schedule.h"

// Two simulated groups, each containing one Cube and two vector cores.
// Each vector produces one row. Both Cubes consume all four rows.
// Every vector then consumes both Cube projections and both square tiles.
constexpr int rows=4, parts=2, width=1024;
struct alignas(512) Packet {
    float w[24*K];
    float input[rows*parts*width];
    float tmp[rows*(K+OFF)+SQ_PARTS];
    float output[rows*32];
};
template<typename T> uint8_t* ptr(T* p) { return reinterpret_cast<uint8_t*>(p); }

void mixed(GM_ADDR address) {
    auto& data=*reinterpret_cast<Packet*>(address);
    const int id=GetBlockIdx();
    if ASCEND_IS_AIC {
        load_cube_w(ptr(data.w));
        preload_b();
        MhSchedule::cube_await_post();
        project<512,true,1024,true,true>(ptr(data.tmp),rows,id);
        MhSchedule::cubes_publish();
    } else {
        auto value=ub<float>(0,parts*width);
        DataCopy(value,gm<float>(ptr(data.input))[id*parts*width],parts*width);
        fence<HardEvent::MTE2_V>();
        Adds(value,value,1.f,parts*width);
        fence<HardEvent::V_MTE3>();
        DataCopy(gm<float>(ptr(data.tmp))[rows*OFF+id*K],value,parts*width);
        MhSchedule::vectors_publish();
        auto z=ub<float>(0,64);
        MhSchedule::vector_await_partials();
        DataCopy(z,gm<float>(ptr(data.tmp))[id*32],DataCopyParams{parts,4,(rows-1)*4,0});
        fence<HardEvent::MTE2_V>();
        Add(z,z,z[32],32);
        fence<HardEvent::V_MTE3>();
        DataCopy(gm<float>(ptr(data.output))[id*32],z,32);
    }
    PipeBarrier<PIPE_ALL>();
}

int main() {
    SetKernelMode(KernelMode::MIX_MODE);
    auto* data=static_cast<Packet*>(GmAlloc(sizeof(Packet)));
    std::memset(data,0,sizeof(Packet));
    for(int j=0;j<24;++j)
        for(int i=0;i<parts*width;++i) data->w[j*K+i]=float((j+1)*(i/width+1));
    for(int t=0;t<rows;++t)
        for(int i=0;i<parts*width;++i) data->input[t*parts*width+i]=float(t);
    ICPU_RUN_KF(mixed,parts,ptr(data));
    int errors=0;
    for(int t=0;t<rows;++t) {
        for(int j=0;j<24+rows;++j) {
            float expected=float(width*(t+1)*(j<24 ? 3*(j+1) : 2*(j-23)));
            float actual=data->output[t*32+j];
            if(expected!=actual) {
                if(errors<4) std::printf("mismatch t=%d j=%d expected=%g actual=%g\n",t,j,expected,actual);
                errors++;
            }
        }
    }
    std::printf("Cubes=%d AIVs=%d values=%d mismatches=%d\n",parts,rows,(24+rows)*rows,errors);
    GmFree(data);
    return errors?1:0;
}
