#include <torch/library.h>
#include <ATen/ATen.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>

using U = uint8_t*;
using T = at::Tensor;
extern "C" void launch_mhc_post(void*, int,U,U,U,U,U,U,U,U,U,float,int);

extern "C" void launch_mhc_mixes(void*,int,U,U,U,U,U,U,U,U,U,U,U,U,U,U,U,float,float,int,int);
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
std::tuple<T,T> post_collapse(const T& x,const T& r,const T& pre,const T& post,
                             const T& comb,const std::optional<T>& gamma,double eps) {
    int n=x.size(0);
    TORCH_CHECK(n==5 || n==6,"mhc910 requires 5 or 6 tokens");
    check(x,x,at::kBFloat16,{n,5120});
    check(r,x,at::kBFloat16,{n,4,5120});
    check(pre,x,at::kFloat,{n,4});
    check(post,x,at::kFloat,{n,4});
    check(comb,x,at::kFloat,{n,4,4});
    if(gamma) check(*gamma,x,at::kBFloat16,{5120});
    auto nr=at::empty_like(r), y=at::empty_like(x);
    auto tmp=at::empty({n,5,8},x.options().dtype(at::kFloat));
    U X=ptr(x),R=ptr(r),P=ptr(pre),B=ptr(post),C=ptr(comb),G=gamma?ptr(*gamma):nullptr;
    U NR=ptr(nr),Y=ptr(y),W=ptr(tmp);
    enqueue("lxr_mhc_post_collapse",[=](void* s) {
        launch_mhc_post(s,n,X,R,P,B,C,G,NR,Y,W,static_cast<float>(eps),G!=nullptr);
    });
    return {nr,y};
}
std::tuple<T,T,T,T,T> mixes(const T& x,const T& r,const T& pre,const T& post,const T& comb,
        const T& weight,const T& scale,const T& base,const T& gamma,double ne,double he,int64_t iters,bool fused) {
    int n=x.size(0);
    TORCH_CHECK(n==5 || n==6,"mhc910 requires 5 or 6 tokens");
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
    auto nr=fused?at::empty_like(r):r, y=fused?at::empty_like(x):x;
    auto np=at::empty_like(post), nc=at::empty_like(comb), na=at::empty_like(pre);
    auto tmp=at::empty({n,fused ? 20480+20*32 : 40*32},x.options().dtype(at::kFloat));
    U X=ptr(x),R=ptr(r),P=ptr(pre),B=ptr(post),C=ptr(comb),G=ptr(gamma),W=ptr(weight),S=ptr(scale),A=ptr(base);
    U NR=ptr(nr),Y=ptr(y),NP=ptr(np),NC=ptr(nc),NA=ptr(na),T0=ptr(tmp);
    enqueue("lxr_mhc_mixes",[=](void* s) {
        launch_mhc_mixes(s,n,X,R,P,B,C,W,S,A,G,NR,Y,NP,NC,NA,T0,ne,he,iters,fused);
    });
    return {nr,y,np,nc,na};
}
}
TORCH_LIBRARY(lxr_mhc910,m) {
    m.def("mixes(Tensor(a) x, Tensor(b) r, Tensor pre, Tensor post, Tensor comb, Tensor weight, Tensor scale, Tensor base, Tensor gamma, float ne, float he, int iters, bool fused) -> (Tensor(b), Tensor(a), Tensor, Tensor, Tensor)");
    m.impl("mixes",c10::DispatchKey::PrivateUse1,&mixes);
    m.def("post_collapse(Tensor x, Tensor r, Tensor pre, Tensor post, Tensor comb, Tensor? gamma, float eps) -> (Tensor, Tensor)");
    m.impl("post_collapse",c10::DispatchKey::PrivateUse1,&post_collapse);
}
