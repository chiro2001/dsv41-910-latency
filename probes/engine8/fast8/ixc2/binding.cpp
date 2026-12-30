#include <torch/library.h>
#include <ATen/ATen.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
namespace {
using T=at::Tensor;
using U=uint8_t*;
extern "C" void ixc2(void*,U,U,U,U,U,int);
std::tuple<T,T> pair(const T& x,const T& w,const T& g,int64_t mode){
    TORCH_CHECK(mode>=0 && mode<=3 && x.sizes()==at::IntArrayRef({6,5120}));
    TORCH_CHECK(w.sizes()==at::IntArrayRef({512,5120}) && w.sizes()==g.sizes());
    auto ptr=[&](const T& t){
        TORCH_CHECK(t.is_contiguous() && t.device()==x.device() && t.scalar_type()==at::kFloat);
        return reinterpret_cast<U>(t.data_ptr());
    };
    auto y=at::empty({6,512},x.options()),h=at::empty_like(y);
    auto stream=c10_npu::getCurrentNPUStream().stream();
    auto a=ptr(x),b=ptr(w),c=ptr(g),u=ptr(y),v=ptr(h);
    at_npu::native::OpCommand cmd;
    cmd.Name("lx_c2_pair").SetCustomHandler([=](){
        ixc2(stream,a,b,c,u,v,int(mode));return 0;
    });
    cmd.Run();
    return {y,h};
}
}
TORCH_LIBRARY(lx_c2,m) {
    m.def("pair(Tensor x,Tensor w,Tensor g,int mode) -> (Tensor,Tensor)");
    m.impl("pair",c10::DispatchKey::PrivateUse1,&pair);
}
