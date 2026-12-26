// One shifted mHC boundary plus the projection that consumes its BF16 output.
#include <torch/library.h>
#include <ATen/ATen.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <array>
#include <vector>
using T = at::Tensor;
using U = uint8_t*;
extern "C" void roll(void*,int,int,int,U*);
extern "C" void launch_gate(void*,int,int,U*);
namespace {
std::vector<T> forward(const at::TensorList x, const T& packed, const std::optional<T>& ws) {
    TORCH_CHECK(x.size()==9 && x[0].dim()==2);
    const int n=x[0].size(0);
    TORCH_CHECK(n==5 || n==6);
    const int width=n==6 ? 384 : 128;
    std::array<U,21> args{};
    auto check=[&](int pos,const T& v,at::ScalarType dtype,at::IntArrayRef shape) {
        TORCH_CHECK(v.device()==x[0].device() && v.is_contiguous() && v.scalar_type()==dtype &&
                    v.sizes()==shape && reinterpret_cast<uintptr_t>(v.data_ptr())%32==0,
                    "bad boundary tensor ",pos," ",v.sizes()," ",v.dtype());
        args[pos]=static_cast<U>(v.data_ptr());
    };
    check(0,x[0],at::kBFloat16,{n,5120});
    check(1,x[1],at::kBFloat16,{n,4,5120});
    check(2,x[2],at::kFloat,{n,4});
    check(3,x[3],at::kFloat,{n,4});
    check(4,x[4],at::kFloat,{n,4,4});
    check(5,x[5],at::kFloat,{24,20480});
    check(6,x[6],at::kFloat,{3});
    check(7,x[7],at::kFloat,{24});
    check(8,x[8],at::kBFloat16,{5120});
    std::vector<T> out;
    for(int i:{1,0,3,4,2}) {
        const auto pos=9+out.size();
        out.emplace_back(at::empty_like(x[i]));
        args[pos]=static_cast<U>(out.back().data_ptr());
    }
    auto alloc=[&](int pos, at::ScalarType dtype,at::IntArrayRef shape) {
        auto v=at::empty(shape,x[0].options().dtype(dtype));
        args[pos]=static_cast<U>(v.data_ptr());
        return v;
    };
    auto scratch=alloc(14,at::kFloat,{n*(20480+20*32)+20*256});
    T raw;
    bool qa=ws.has_value();
    if(qa) {
        out.push_back(alloc(15,at::kChar,{n,5120}));
        out.push_back(alloc(16,at::kFloat,{n}));
        check(17,packed,at::kChar,{19,160,96,32});
        raw=alloc(18,at::kInt,{n,1792});
        check(19,*ws,at::kBFloat16,{1792});
        out.push_back(alloc(20,at::kBFloat16,{n,1792}));
    } else {
        check(15,packed,at::kBFloat16,{width/32,320,32,16});
        out.push_back(alloc(16,at::kFloat,{n,width}));
    }
    auto stream=c10_npu::getCurrentNPUStream().stream();
    at_npu::native::OpCommand cmd;
    cmd.Name(qa ? "lxr_roll_qkv" : "lxr_roll_gate").SetCustomHandler([=]() {
        auto p=args;
        if(qa) roll(stream,n,1,7,p.data());
        else launch_gate(stream,n,width,p.data());
        return 0;
    });
    cmd.Run();
    return out;
}
}
TORCH_LIBRARY(lxr_boundary,m) {
    m.def("run(Tensor[] input, Tensor packed, Tensor? weight_scale) -> Tensor[]");
    m.impl("run",c10::DispatchKey::PrivateUse1,&forward);
}
