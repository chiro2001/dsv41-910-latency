#include <torch/library.h>
#include <ATen/ATen.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
namespace {
using U=uint8_t*;
using T=at::Tensor;
extern "C" void ix_long(void*,int,int,int,int,U*,int);
std::tuple<T,T,T,T,T> run(const T& qi,const T& qs,const T& w,const T& ws,const T& c,const T& s,
                           const T& lut,const T& x,const T& hw,int64_t mode,bool audit){
    auto ptr=[](const T& a){return reinterpret_cast<U>(a.data_ptr());};
    auto check=[&](const T& a,at::ScalarType t,at::IntArrayRef shape){
        TORCH_CHECK(a.device()==qi.device()&&a.scalar_type()==t&&a.sizes()==shape&&a.is_contiguous(),
                    "index project expected ",shape," ",t,", received ",a.sizes()," ",a.scalar_type());
    };
    auto count=qi.size(0);
    TORCH_CHECK((count==6||count==12||count==24||count==48) && mode>=0 && mode<=2 && (mode||count==6));
    int n=count;
    check(qi,at::kChar,{n,1280});
    TORCH_CHECK(qs.device()==qi.device()&&qs.scalar_type()==at::kFloat&&qs.is_contiguous()&&qs.numel()==n);
    if(mode==1)check(w,at::kChar,{4096,1280});
    else check(w,at::kChar,{8,512*1280});
    check(ws,at::kBFloat16,{4096});
    check(x,at::kBFloat16,{n,5120});
    check(hw,at::kBFloat16,{32,5120});
    check(lut,at::kInt,{128});
    for(const auto& v:{c,s})TORCH_CHECK(v.device()==qi.device() && v.scalar_type()==at::kFloat &&
        v.dim()>=2 && v.size(0)>=n && v.size(-1)==64 && v.stride(-1)==1 &&
        v.stride(0)>=64 && v.stride(0)<=(1<<20) && v.stride(0)%8==0);
    auto raw=at::empty({n,4096},qi.options().dtype(at::kInt));
    auto out=at::empty({n,32,128},qi.options());
    auto sf=at::empty({n,32},qi.options().dtype(at::kHalf));
    auto y=at::empty({audit?n:0,32,128},x.options());
    auto hy=at::empty({n,32},x.options());
    auto head=at::empty_like(sf);
    auto coeff=at::empty({mode?0:n,32,16},sf.options());
    auto stream=c10_npu::getCurrentNPUStream().stream();
    int cs=c.stride(0),ss=s.stride(0);
    std::array<U,16> args{ptr(qi),ptr(w),ptr(ws),ptr(qs),ptr(c),ptr(s),ptr(lut),ptr(raw),
                           ptr(y),ptr(out),ptr(sf),ptr(head),ptr(coeff),ptr(x),ptr(hw),ptr(hy)};
    at_npu::native::OpCommand cmd;
    cmd.Name("lxr_ix_long").SetCustomHandler([=]() -> int {
        auto a=args;
        ix_long(stream,n,cs,ss,audit,a.data(),mode);
        return 0;
    });
    cmd.Run();
    return {out,sf,head,y,hy};
}
}
TORCH_LIBRARY(lxr_ix_long,m){
    m.def("run(Tensor qi,Tensor qs,Tensor weights,Tensor scales,Tensor c,Tensor s,Tensor lut,Tensor x,Tensor hw,int mode,bool audit) -> (Tensor, Tensor, Tensor, Tensor, Tensor)");
    m.impl("run",c10::DispatchKey::PrivateUse1,&run);
}
