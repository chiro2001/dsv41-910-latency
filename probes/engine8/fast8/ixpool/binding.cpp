#include <torch/library.h>
#include <ATen/ATen.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <array>
namespace {
using T=at::Tensor;
using U=uint8_t*;
extern "C" void ixpool(void*,U*,int,int);
std::tuple<T,T,T> run(const T& x,const T& w,const std::optional<T>& g,const std::optional<T>& ring,const std::optional<T>& md,bool audit){
    auto ptr=[&](const T& t,at::ScalarType st){
        TORCH_CHECK(t.is_contiguous()&&t.device()==x.device()&&t.scalar_type()==st);
        return reinterpret_cast<U>(t.data_ptr());
    };
    TORCH_CHECK(x.sizes()==at::IntArrayRef({6,512})&&w.sizes()==at::IntArrayRef({512}));
    TORCH_CHECK(g.has_value()==ring.has_value() && ring.has_value()==md.has_value());
    int pages=0;
    std::array<U,8> args{};
    args[0]=ptr(x,g?at::kFloat:at::kBFloat16);
    args[4]=ptr(w,at::kBFloat16);
    if(g){
        TORCH_CHECK(g->sizes()==x.sizes()&&md->sizes()==at::IntArrayRef({5,1}));
        TORCH_CHECK(ring->dim()==3&&ring->size(1)==32&&ring->size(2)==1024);
        TORCH_CHECK(ring->size(0)>0&&ring->size(0)<(1<<24));
        pages=ring->size(0);
        args[1]=ptr(*g,at::kFloat);args[2]=ptr(*ring,at::kFloat);args[3]=ptr(*md,at::kInt);
    }
    auto raw=at::empty({audit&&g?6:0,512},w.options());
    auto y=at::empty({6,512},w.options());
    auto inv=at::empty({audit?6:0,8},x.options().dtype(at::kFloat));
    if(audit&&g)args[5]=ptr(raw,at::kBFloat16);
    args[6]=ptr(y,at::kBFloat16);
    if(audit)args[7]=ptr(inv,at::kFloat);
    auto stream=c10_npu::getCurrentNPUStream().stream();
    at_npu::native::OpCommand cmd;
    cmd.Name("lx_ixpool").SetCustomHandler([=](){auto p=args;ixpool(stream,p.data(),pages,int(audit));return 0;});
    cmd.Run();
    return {raw,y,inv};
}
}
TORCH_LIBRARY(lx_ixpool,m){
    m.def("run(Tensor x,Tensor w,Tensor? gate=None,Tensor(a!)? ring=None,Tensor? meta=None,bool audit=False) -> (Tensor,Tensor,Tensor)");
    m.impl("run",c10::DispatchKey::PrivateUse1,&run);
}
