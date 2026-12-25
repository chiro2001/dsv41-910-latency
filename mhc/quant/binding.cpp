#include <torch/library.h>
#include <ATen/ATen.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>

using U = uint8_t*;
using T = at::Tensor;
extern "C" void launch_mhc910_quant(void*,int,U,U,U,U,U,U,U,U,U,U,U,U,U,U,U,U,U,float,float,int,int);
namespace {
U ptr(const T& t) { return reinterpret_cast<U>(t.data_ptr()); }
void check(const T& t,const T& ref,at::ScalarType dtype,at::IntArrayRef shape) {
    TORCH_CHECK(t.device()==ref.device() && t.scalar_type()==dtype && t.is_contiguous() &&
                t.sizes()==shape, "mhc910 expected contiguous ",shape," ",dtype,
                " on ",ref.device(),", got ", t.sizes()," ",t.dtype()," on ",t.device());
}
template<typename F>
void enqueue(const char* name,F fn) {
    auto s=c10_npu::getCurrentNPUStream().stream();
    at_npu::native::OpCommand cmd;
    cmd.Name(name);
    cmd.SetCustomHandler([=]() -> int { fn(s); return 0; });
    cmd.Run();
}
std::tuple<T,T,T,T,T,T,T,T> forward(const T& x,const T& r,const T& pre,const T& post,const T& comb,
        const T& weight,const T& scale,const T& base,const T& gamma,double ne,double he,int64_t iters,int64_t mode) {
    int n=x.size(0);
    TORCH_CHECK(n==5 || n==6,"mhc910 requires 5 or 6 tokens");
    TORCH_CHECK(mode>=0 && mode<=3,"invalid mode");
    TORCH_CHECK(iters>0 && iters<=64,"invalid Sinkhorn iteration count");
    check(x,x,at::kBFloat16,{n,5120});
    check(r,x,at::kBFloat16,{n,4,5120});
    check(pre,x,at::kFloat,{n,4});
    check(post,x,at::kFloat,{n,4});
    check(comb,x,at::kFloat,{n,4,4});
    check(weight,x,at::kFloat,{24,20480});
    check(scale,x,at::kFloat,{3});
    check(base,x,at::kFloat,{24});
    check(gamma,x,at::kBFloat16,{5120});
    auto nr=at::empty_like(r), y=at::empty_like(x);
    auto np=at::empty_like(post), nc=at::empty_like(comb), na=at::empty_like(pre);
    const int64_t scratch=n*(20480+20*32)+20*256+((mode&32) ? n*(2560+8) : 0);
    auto tmp=at::empty({scratch},x.options().dtype(at::kFloat));
    auto q=at::empty({n,5120},x.options().dtype(at::kChar));
    auto s=at::empty({n},x.options().dtype(at::kFloat));
    U Q=ptr(q),Sout=ptr(s);
    U X=ptr(x),R=ptr(r),P=ptr(pre),B=ptr(post),C=ptr(comb),G=ptr(gamma),W=ptr(weight),S=ptr(scale),A=ptr(base);
    U NR=ptr(nr),Y=ptr(y),NP=ptr(np),NC=ptr(nc),NA=ptr(na),T0=ptr(tmp);
    enqueue("lxr_mhc910_quant",[=](void* s) {
        launch_mhc910_quant(s,n,X,R,P,B,C,W,S,A,G,NR,Y,NP,NC,NA,T0,Q,Sout,ne,he,iters,mode);
    });
    return {nr,y,np,nc,na,q,s,tmp};
}
}
TORCH_LIBRARY(lxr_mhc910_quant,m) {
    m.def("forward(Tensor x, Tensor r, Tensor pre, Tensor post, Tensor comb, Tensor weight, Tensor scale, Tensor base, Tensor gamma, float ne, float he, int iters, int mode) -> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)");
    m.impl("forward",c10::DispatchKey::PrivateUse1,&forward);
}
