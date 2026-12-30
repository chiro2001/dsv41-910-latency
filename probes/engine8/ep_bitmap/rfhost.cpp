// Three queue submissions retain the shared-expert events from vLLM-Ascend.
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


extern "C" void q15(void*,Ptr,Ptr,Ptr,Ptr,Ptr,Ptr,Ptr,U,U,Ptr,Ptr,U,U);
extern "C" void u15(void*,Ptr,Ptr,Ptr,Ptr,Ptr,U,U,U,U);
extern "C" void a15(void*,Ptr,Ptr,Ptr,Ptr,Ptr,Ptr,Ptr,Ptr,U);
std::tuple<Tensor,Tensor,Tensor,Tensor> choose(const Tensor& gate,const Tensor& bias,const Tensor& input,int64_t use_mask,int64_t first,const Tensor& tokens,const Tensor& vision,int64_t lo){
    TORCH_CHECK(tokens.device()==input.device() && tokens.is_contiguous() && tokens.numel()==6);
    TORCH_CHECK(tokens.scalar_type()==at::kInt || tokens.scalar_type()==at::kLong);
    TORCH_CHECK(lo>0 && lo<2147483643);
    auto t=ptr(tokens),v=arg(input,vision,at::kFloat,{384});
    U wide=tokens.scalar_type()==at::kLong;
    TORCH_CHECK(first>=0 && first<384 && first%48==0);
    TORCH_CHECK(use_mask==1);
    auto lg=arg(input,gate,at::kFloat,{6,384});
    auto b=arg(input,bias,at::kFloat,{384});
    auto i=arg(input,input,at::kBFloat16,{6,5120});
    auto scores=at::empty({6,6},gate.options());
    auto ids=at::empty({48},gate.options().dtype(at::kInt));
    auto bits=at::empty({6,5120},gate.options().dtype(at::kChar));
    auto scale=at::empty({6},gate.options());
    auto p=ptr(scores),j=ptr(ids),q=ptr(bits),u=ptr(scale);
    auto stream=current(input);
    at_npu::native::OpCommand cmd;
    cmd.Name("lx_rfast").SetCustomHandler([=](){
        q15(stream,lg,b,i,j,p,q,u,first,use_mask,t,v,lo,wide);
        return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
    });
    cmd.Run();
    return {scores,ids,bits,scale};
}

std::tuple<Tensor,Tensor,Tensor,Tensor> up(const Tensor& x,const Tensor& scale,const Tensor& ids,
    const Tensor& w,const Tensor& sc,const Tensor& bias,
    int64_t first,int64_t block,int64_t sched,int64_t use_mask,int64_t grid,int64_t usched) {
    TORCH_CHECK(use_mask==8 && grid==18 && usched==0);
    int64_t e=w.size(0), t=e==48?6:5, k=e==48?6:3, m=t*k;
    TORCH_CHECK((e==48 || e==16) && first>=0 && first<8*e && first%e==0);
    TORCH_CHECK(sched>=0 && sched<8 && (block==64 || block==128 || block==192 ||
                                       block==256 || block==384 || block==768));
    TORCH_CHECK(t==6); auto in=arg(x,scale,at::kFloat,{t}); auto i=arg(x,x,at::kChar,{t,H}), labels=arg(x,ids,at::kInt,{48});
    auto weight=arg(x,w,at::kInt,{e,H,2*I/8},false), scales=arg(x,sc,at::kLong,{e,2*I});
    auto b=arg(x,bias,at::kFloat,{e,2*I});
    auto idx=at::empty({m},ids.options()), tags=at::empty_like(idx);
    auto raw=at::empty({48,12,2*I},x.options().dtype(at::kHalf));
    auto mid=at::empty({m,I},x.options());
    auto sm=at::empty({m},x.options().dtype(at::kFloat));
    auto j=ptr(idx), p=ptr(tags), r=ptr(raw), q=ptr(mid), s=ptr(sm);
    auto stream=current(x);
    at_npu::native::OpCommand cmd;
    cmd.Name("lxr_us17").SetCustomHandler([=](){
        u15(stream,i,labels,weight,scales,r,first,grid,usched,use_mask);
        a15(stream,r,p,b,in,q,s,labels,j,first);
        return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
    });
    cmd.Run();
    return {mid,sm,idx,tags};
}


}
TORCH_LIBRARY(lxr_us17,m) {
    m.def("choose(Tensor logits, Tensor bias, Tensor x, int use_mask, int first, Tensor tokens, Tensor vision, int lo) -> (Tensor, Tensor, Tensor, Tensor)");
    m.impl("choose",c10::DispatchKey::PrivateUse1,&choose);
    m.def("up(Tensor bits, Tensor scale, Tensor ids, Tensor w, Tensor sc, Tensor bias, int first, int block, int sched, int use_mask, int grid, int usched) -> (Tensor, Tensor, Tensor, Tensor)");
    m.impl("up",c10::DispatchKey::PrivateUse1,&up);
}
