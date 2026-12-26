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
#ifdef LX_ROLL_PIECE
extern "C" void roll_piece(void*,int,int,int,U*);
#endif
extern "C" void launch_gate(void*,int,int,U*);
#ifdef LX_DUMMY_SIO
extern "C" void launch_exchange(void*,int,int,U*);
extern "C" void roll_exchange(void*,int,int,int,U*);
#endif
#ifdef LX_DUAL
extern "C" void dual_gate(void*,U*,int);
#endif
namespace {
std::vector<T> project(const at::TensorList x, const T& packed, const std::optional<T>& ws, int mode
#ifdef LX_DUMMY_SIO
                       , int64_t local, int64_t remote
#endif
                       ) {
    TORCH_CHECK(x.size()==9 && x[0].dim()==2);
    const int n=x[0].size(0);
    TORCH_CHECK(n==5 || n==6);
    const int width=n==6 ? 384 : 128;
#ifdef LX_DUMMY_SIO
    TORCH_CHECK(local>0 && remote>0 && local!=remote && (local|remote)%128==0);
    std::array<U,23> args{};
#else
    std::array<U,21> args{};
#endif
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
#ifdef LX_DUAL
        if(mode>=0) {
            TORCH_CHECK(n==6 && mode<6);
            out.push_back(alloc(17,at::kChar,{n,5120}));
            out.push_back(alloc(18,at::kFloat,{n}));
            out.push_back(alloc(19,at::kChar,{n,5120}));
            out.push_back(alloc(20,at::kFloat,{n}));
        }
#endif
    }
    auto stream=c10_npu::getCurrentNPUStream().stream();
    at_npu::native::OpCommand cmd;
#ifdef LX_DUMMY_SIO
    args[qa?21:17]=reinterpret_cast<U>(local);
    args[qa?22:18]=reinterpret_cast<U>(remote);
    cmd.Name(qa ? "lxr_ipc_qkv" : "lxr_ipc_gate").SetCustomHandler([=]() {
        auto p=args;
        if(qa) roll_exchange(stream,n,1,7,p.data());
        else launch_exchange(stream,n,width,p.data());
#else
    cmd.Name(mode==-2 ? "lxr_roll_piece" : qa ? "lxr_roll_qkv" : "lxr_roll_gate").SetCustomHandler([=]() {
        auto p=args;
#ifdef LX_ROLL_PIECE
        if(mode==-2) roll_piece(stream,n,1,7,p.data());
        else
#endif
        if(qa) roll(stream,n,1,7,p.data());
#ifdef LX_DUAL
        else if(mode>=0) dual_gate(stream,p.data(),mode);
#endif
        else launch_gate(stream,n,width,p.data());
#endif
        return 0;
    });
    cmd.Run();
    return out;
}
#ifdef LX_DUMMY_SIO
std::vector<T> ipc(const at::TensorList x,const T& packed,const std::optional<T>& ws,
                   int64_t local, int64_t remote) {
    return project(x,packed,ws,-1,local,remote);
}
}
TORCH_LIBRARY(lxr_ipc,m) {
    m.def("step(Tensor[] input, Tensor packed, Tensor? ws, int local, int remote) -> Tensor[]");
    m.impl("step",c10::DispatchKey::PrivateUse1,&ipc);
}
#else
std::vector<T> forward(const at::TensorList x, const T& packed, const std::optional<T>& ws) {
    return project(x,packed,ws,-1);
}
#ifdef LX_ROLL_PIECE
std::vector<T> piece(const at::TensorList x, const T& packed, const T& ws) {
    return project(x,packed,ws,-2);
}
#endif
#ifdef LX_DUAL
std::vector<T> dual(const at::TensorList x, const T& packed, int64_t mode) {
    TORCH_CHECK(mode>=0 && mode<6);
    return project(x,packed,std::nullopt,mode);
}
#endif
}
TORCH_LIBRARY(lxr_boundary,m) {
    m.def("run(Tensor[] input, Tensor packed, Tensor? weight_scale) -> Tensor[]");
    m.impl("run",c10::DispatchKey::PrivateUse1,&forward);
#ifdef LX_ROLL_PIECE
    m.def("piece(Tensor[] input, Tensor packed, Tensor weight_scale) -> Tensor[]");
    m.impl("piece",c10::DispatchKey::PrivateUse1,&piece);
#endif
#ifdef LX_DUAL
    m.def("dual(Tensor[] input, Tensor packed, int mode) -> Tensor[]");
    m.impl("dual",c10::DispatchKey::PrivateUse1,&dual);
#endif
}
#endif
