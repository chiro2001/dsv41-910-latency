#include <ATen/ATen.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <torch_npu/csrc/framework/FormatHelper.h>
namespace {
using at::Tensor;
using Ptr=uint8_t*;
using U=uint32_t;
extern "C" void lx_send_slots(void*,Ptr,Ptr,Ptr,U,U);
extern "C" void lx_fold_slots(void*,Ptr,Ptr,Ptr,Ptr,Ptr,U,U,U,U);

Ptr ptr(const Tensor& x) {return static_cast<Ptr>(x.data_ptr());}
Ptr get(const Tensor& like,const Tensor& x,at::ScalarType type,at::IntArrayRef size) {
    TORCH_CHECK(like.device()==x.device() && x.scalar_type()==type && x.sizes()==size);
    TORCH_CHECK(x.is_contiguous() && reinterpret_cast<uintptr_t>(x.data_ptr())%32==0);
    TORCH_CHECK(at_npu::native::FormatHelper::IsBaseFormatType(x));
    return ptr(x);
}

Tensor pack_routes(const Tensor& raw,const Tensor& index) {
    auto s=c10_npu::getCurrentNPUStream();
    TORCH_CHECK(s.device_index()==raw.device().index());
    TORCH_CHECK(index.dim()==3 && index.size(0)==8 && raw.dim()==2);
    int64_t cap=raw.size(0),rows=index.size(1),k=index.size(2),total=8*rows*k;
    TORCH_CHECK(cap>0 && cap<=512 && rows>=1 && rows<=6 && (k==6 || k==3));
    auto x=get(raw,raw,at::kBFloat16,{cap,5120});
    auto i=get(raw,index,at::kInt,{8,rows,k});
    auto out=at::empty({8,rows,k,5120},raw.options());
    auto y=ptr(out);
    auto stream=s.stream();
    at_npu::native::OpCommand cmd;
    cmd.Name("lx_return_send").SetCustomHandler([=](){
        lx_send_slots(stream,x,i,y,cap,total);
        return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
    });
    cmd.Run();
    return out;
}

Tensor sum_routes(const Tensor& packet,const Tensor& ids,const Tensor& scores,const Tensor& active,int64_t tiles) {
    auto s=c10_npu::getCurrentNPUStream();
    TORCH_CHECK(s.device_index()==packet.device().index());
    TORCH_CHECK(packet.dim()==4);
    int64_t banks=packet.size(0),rows=packet.size(1),k=packet.size(2);
    TORCH_CHECK((banks==1 || banks==8) && rows>=1 && rows<=6 && (k==3 || k==6));
    TORCH_CHECK(tiles==4 || tiles==8 || tiles==16 || tiles==20);
    auto p=get(packet,packet,at::kBFloat16,{banks,rows,k,5120});
    auto i=get(packet,ids,at::kInt,{rows,k});
    auto w=get(packet,scores,at::kFloat,{rows,k});
    auto m=get(packet,active,at::kInt,{rows});
    auto out=at::empty({rows,5120},packet.options());
    auto y=ptr(out);
    auto stream=s.stream();
    at_npu::native::OpCommand cmd;
    cmd.Name("lx_return_fold").SetCustomHandler([=](){
        lx_fold_slots(stream,p,i,w,m,y,rows,banks,k,tiles);
        return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
    });
    cmd.Run();
    return out;
}
}
TORCH_LIBRARY(lx_return,m) {
    m.def("send(Tensor raw, Tensor index) -> Tensor");
    m.def("fold(Tensor packet, Tensor ids, Tensor scores, Tensor active, int tiles) -> Tensor");
    m.impl("send",c10::DispatchKey::PrivateUse1,&pack_routes);
    m.impl("fold",c10::DispatchKey::PrivateUse1,&sum_routes);
}
