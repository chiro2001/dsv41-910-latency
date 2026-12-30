// Three launches in one stream-ordered command. Diagnostic dummy T6 only.
// This operator never performs EP communication or modifies the expert map.
#include <ATen/ATen.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <torch_npu/csrc/framework/FormatHelper.h>

namespace {
using at::Tensor;
using Ptr = uint8_t*;
using U = uint32_t;
constexpr int H = 5120, I = 2304;
Ptr ptr(const Tensor& a) { return static_cast<Ptr>(a.data_ptr()); }
Ptr arg(const Tensor& x,const Tensor& a,at::ScalarType type,at::IntArrayRef dims,bool nd=true) {
    TORCH_CHECK(a.device()==x.device() && a.is_contiguous() && a.scalar_type()==type);
    TORCH_CHECK(a.sizes()==dims && reinterpret_cast<uintptr_t>(a.data_ptr())%32==0);
    TORCH_CHECK(at_npu::native::FormatHelper::IsBaseFormatType(a)==nd);
    return ptr(a);
}
auto current(const Tensor& a) {
    auto s=c10_npu::getCurrentNPUStream();
    TORCH_CHECK(s.device_index()==a.device().index());
    return s.stream();
}


extern "C" void route_clock(void*,Ptr,Ptr,Ptr,Ptr,Ptr,Ptr,Ptr,Ptr,Ptr,Ptr,Ptr,Ptr,Ptr,Ptr,Ptr,U);
std::vector<Tensor> up(const Tensor& x,const Tensor& scale,const Tensor& ids,
    const Tensor& w,const Tensor& sc,const Tensor& bias,
    int64_t first,int64_t block,int64_t sched,int64_t use_mask,int64_t grid,int64_t usched,const Tensor& down,const Tensor& ds,const Tensor& clock) {
    auto log=arg(x,clock,at::kLong,{65,74,16});
    TORCH_CHECK(use_mask==8 && grid==18 && usched==0);
    constexpr int64_t e=48, t=6, m=36;
    TORCH_CHECK(w.size(0)==e && first>=0 && first<8*e && first%e==0);
    TORCH_CHECK(sched>=0 && sched<8 && (block==64 || block==128 || block==192 ||
                                       block==256 || block==384 || block==768));
    auto in=arg(x,scale,at::kFloat,{t}); auto i=arg(x,x,at::kChar,{t,H}), labels=arg(x,ids,at::kInt,{48});
    auto weight=arg(x,w,at::kInt,{e,H,2*I/8},false), scales=arg(x,sc,at::kLong,{e,2*I});
    auto b=arg(x,bias,at::kFloat,{e,2*I});
    auto idx=at::empty({m},ids.options()), tags=at::empty_like(idx);
    auto raw=at::empty({48,12,2*I},x.options().dtype(at::kHalf));
    auto mid=at::empty({m,I},x.options());
    auto sm=at::empty({m},x.options().dtype(at::kFloat));
    auto j=ptr(idx), p=ptr(tags), r=ptr(raw), q=ptr(mid), s=ptr(sm);
    auto dw=arg(x,down,at::kInt,{e,I,H/8},false);
    auto sw=arg(x,ds,at::kLong,{e,1,H});
    auto out=at::empty({72,H},raw.options());
    auto dy=ptr(out);
    auto stream=current(x);
    at_npu::native::OpCommand cmd;
    cmd.Name("route_clock").SetCustomHandler([=](){
        route_clock(stream,i,labels,weight,scales,r,p,b,in,q,s,j,dw,sw,dy,log,first);
        return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
    });
    cmd.Run();
    return {mid,sm,idx,tags,out};
}
}
TORCH_LIBRARY(lxr_ep_clock,m) {
    m.def("up(Tensor bits, Tensor scale, Tensor ids, Tensor w, Tensor sc, Tensor bias, int first, int block, int sched, int use_mask, int grid, int usched, Tensor dw, Tensor ds, Tensor(a!) clock) -> Tensor[]");
    m.impl("up",c10::DispatchKey::PrivateUse1,&up);
}
