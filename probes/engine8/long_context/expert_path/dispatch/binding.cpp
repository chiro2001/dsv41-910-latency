#include <ATen/ATen.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <torch_npu/csrc/framework/FormatHelper.h>
namespace {
using at::Tensor;
using Ptr=uint8_t*;
using U=uint32_t;
extern "C" void lx_make_packet(void*,Ptr,Ptr,Ptr,Ptr,U,U);
extern "C" void lx_recv_packet(void*,Ptr,Ptr,Ptr,Ptr,Ptr,U,U,U);
Ptr ptr(const Tensor& x){return static_cast<Ptr>(x.data_ptr());}
Ptr get(const Tensor& like,const Tensor& x,at::ScalarType type,at::IntArrayRef size){
    TORCH_CHECK(like.device()==x.device() && x.scalar_type()==type && x.sizes()==size);
    TORCH_CHECK(x.is_contiguous() && reinterpret_cast<uintptr_t>(x.data_ptr())%32==0);
    TORCH_CHECK(at_npu::native::FormatHelper::IsBaseFormatType(x));
    return ptr(x);
}

Tensor pack_x(const Tensor& x,const Tensor& ids,const Tensor& valid) {
    auto s=c10_npu::getCurrentNPUStream();
    TORCH_CHECK(s.device_index()==x.device().index() && ids.dim()==2);
    int64_t n=ids.size(0),k=ids.size(1);
    TORCH_CHECK(n>=1 && n<=48 && (k==6 || k==3));
    auto a=get(x,x,at::kBFloat16,{n,5120});
    auto b=get(x,ids,at::kInt,{n,k});
    auto c=get(x,valid,at::kInt,{n});
    auto result=at::empty({n,5152},x.options().dtype(at::kChar));
    auto d=ptr(result);
    auto stream=s.stream();
    at_npu::native::OpCommand cmd;
    cmd.Name("lx_route_quant").SetCustomHandler([=](){
        lx_make_packet(stream,a,b,c,d,n,k);
        return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
    });
    cmd.Run();
    return result;
}

std::tuple<Tensor,Tensor,Tensor,Tensor> route_x(const Tensor& packets,int64_t rank,int64_t k) {
    auto s=c10_npu::getCurrentNPUStream();
    TORCH_CHECK(s.device_index()==packets.device().index() && packets.dim()==2);
    int64_t n=packets.size(0),e=k==6 ? 48 : 16;
    TORCH_CHECK(n>0 && n<=48 && n%8==0 && (k==6 || k==3) && 0<=rank && rank<8);
    auto p=get(packets,packets,at::kChar,{n,5152});
    // 仅前 sum(groups) 行有效，沿用原有投影的有效区约定。
    auto x=at::empty({n*k,5120},packets.options());
    auto z=at::empty({n*k},packets.options().dtype(at::kFloat));
    auto g=at::empty({e},packets.options().dtype(at::kInt));
    auto i=at::empty({8,n/8,k},packets.options().dtype(at::kInt));
    auto a=ptr(x),b=ptr(z),c=ptr(g),d=ptr(i);
    auto stream=s.stream();
    at_npu::native::OpCommand cmd;
    cmd.Name("lx_route_recv").SetCustomHandler([=](){
        lx_recv_packet(stream,p,a,b,c,d,rank,n,k);
        return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
    });
    cmd.Run();
    return {x,z,g,i};
}
}
TORCH_LIBRARY(lx_route,m){
    m.def("pack(Tensor x, Tensor ids, Tensor valid) -> Tensor");
    m.def("recv(Tensor packets, int rank, int topk) -> (Tensor, Tensor, Tensor, Tensor)");
    m.impl("pack",c10::DispatchKey::PrivateUse1,&pack_x);
    m.impl("recv",c10::DispatchKey::PrivateUse1,&route_x);
}
