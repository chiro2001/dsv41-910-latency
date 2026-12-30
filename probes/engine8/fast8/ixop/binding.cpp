#include <torch/library.h>
#include <ATen/ATen.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>

namespace {
using U=uint8_t*;
using T=at::Tensor;
U ptr(const T& t) {return reinterpret_cast<U>(t.data_ptr());}
extern "C" void ixq(void*,int,int,int,int,U*);
std::tuple<T,T,T> query_rope(const T& qi,const T& qs,const T& weights,const T& scales,const T& c,const T& s,
             const T& lut,int64_t mode,const std::optional<T>& head,const std::optional<T>& coeff,
             const std::optional<T>& hx,const std::optional<T>& hw,const std::optional<T>& hy,const std::optional<T>& projected) {
    TORCH_CHECK(mode>=0 && mode<=1 && qi.dim()==2 && qi.size(1)==1280);
    const int n=qi.size(0);
    TORCH_CHECK(n==6);
    for(const auto& x : {qi,qs,weights,scales,lut}) {
        TORCH_CHECK(x.device()==qi.device() && x.is_contiguous());
    }
    TORCH_CHECK(qi.scalar_type()==at::kChar && qs.scalar_type()==at::kFloat && qs.numel()==n);
    TORCH_CHECK(weights.scalar_type()==at::kChar && weights.dim()==2 &&
                weights.size(0)==8 && weights.size(1)==512*1280);
    TORCH_CHECK(scales.scalar_type()==at::kBFloat16 && scales.numel()==4096);
    TORCH_CHECK(lut.scalar_type()==at::kInt && lut.numel()==128);
    for (const auto& x : {c,s}) {
        TORCH_CHECK(x.device()==qi.device() && x.scalar_type()==at::kFloat && x.dim()>=2 &&
                    x.size(0)>=n && x.size(-1)==64 && x.stride(-1)==1 &&
                    x.stride(0)>=64 && x.stride(0)<=(1<<20));
    }
    bool joint=hx.has_value();
    TORCH_CHECK(joint, "Index head projection is required");
    TORCH_CHECK(hw.has_value()==joint && hy.has_value()==joint && projected.has_value()==joint);
    TORCH_CHECK((joint || head.has_value())==coeff.has_value() && !(joint && head.has_value()));
    U tx=nullptr,tw=nullptr,ty=nullptr;
    U p=nullptr,u=nullptr;
    if(head){
        for(const auto& a:{*head,*coeff})TORCH_CHECK(a.device()==qi.device()&&a.scalar_type()==at::kHalf&&a.is_contiguous());
        TORCH_CHECK(head->numel()==192 && coeff->numel()==3072);
        p=ptr(*head);u=ptr(*coeff);
    }
    if(joint){
        for(const auto& a:{*hx,*hw,*hy})TORCH_CHECK(a.device()==qi.device()&&a.scalar_type()==at::kBFloat16&&a.is_contiguous());
        for(const auto& a:{*projected,*coeff})TORCH_CHECK(a.device()==qi.device()&&a.scalar_type()==at::kHalf&&a.is_contiguous());
        TORCH_CHECK(hx->sizes()==at::IntArrayRef({6,5120}) && hw->sizes()==at::IntArrayRef({32,5120}));
        TORCH_CHECK(hy->numel()==192 && projected->numel()==192 && coeff->numel()==3072);
        tx=ptr(*hx);tw=ptr(*hw);ty=ptr(*hy);p=ptr(*projected);u=ptr(*coeff);
    }
    auto raw=at::empty({n,4096},qi.options().dtype(at::kInt));
    auto q=at::empty({n,32,128},qi.options());
    auto scale=at::empty({n,32},qi.options().dtype(at::kHalf));
    auto y=at::empty({n,32,128},qi.options().dtype(at::kBFloat16));
    const int cs=c.stride(0),ss=s.stride(0);
    auto stream=c10_npu::getCurrentNPUStream().stream();
    U x=ptr(qi),w=ptr(weights),ws=ptr(scales),xs=ptr(qs),cx=ptr(c),sx=ptr(s),l=ptr(lut),
        buf=ptr(raw),out=ptr(y),i=ptr(q),f=ptr(scale);
    at_npu::native::OpCommand cmd;
    cmd.Name("lxr_ixq").SetCustomHandler([=]() -> int {
        U args[]={x,w,ws,xs,cx,sx,l,buf,out,i,f,p,u,tx,tw,ty};
        ixq(stream,n,cs,ss,mode,args);
        return 0;
    });
    cmd.Run();
    return {y,q,scale};
}
}
TORCH_LIBRARY(lx_ixq,m) {
    m.def("query_rope(Tensor qi,Tensor qs,Tensor weights,Tensor scales,Tensor c,Tensor s,Tensor lut,int mode,Tensor? head=None,Tensor(a!)? coeff=None,Tensor? hx=None,Tensor? hw=None,Tensor(b!)? hy=None,Tensor(c!)? projected=None) -> (Tensor,Tensor,Tensor)");
    m.impl("query_rope",c10::DispatchKey::PrivateUse1,&query_rope);
}
