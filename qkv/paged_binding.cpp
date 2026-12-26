// Paged, single-request, non-compressed BF16 sliding window for 910.
#include <torch/library.h>
#include <ATen/ATen.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <array>
#include <climits>

extern "C" void lx_paged(void*,int,int,int,int,int,int,uint8_t**);
extern "C" void lx_sparse(void*,int,int,int,int,int,int,int,int,uint8_t**);
extern "C" void lx_prefix(void*,int,int,int,int,int,int,int,int,uint8_t**);
namespace {
using T = at::Tensor;
std::tuple<T,std::optional<T>> group(const T& q, const T& kv, const T& sink, const T& seq, const T& pages,
         const std::optional<T>& cmp,const std::optional<T>& cmp_pages,int64_t ratio,
         const std::optional<T>& indices,const std::optional<T>& lengths,
         const std::optional<T>& cos,const std::optional<T>& sin,const std::optional<T>& lut,
         const std::optional<T>& previous) {
    const int64_t tokens=q.size(0);
    TORCH_CHECK((tokens==5 || tokens==6) && q.sizes()==at::IntArrayRef({tokens,8,512}));
    TORCH_CHECK(kv.dim()==4 && kv.size(0)>0 && kv.size(0)<=INT_MAX/128 &&
                kv.size(1)==128 && kv.size(2)==1 && kv.size(3)==512 &&
                kv.device()==q.device() && kv.scalar_type()==at::kBFloat16 &&
                kv.stride(3)==1 && kv.stride(1)==512 && kv.stride(0)>=65536 &&
                kv.stride(0)<=INT_MAX && kv.stride(0)%16==0);
    TORCH_CHECK(sink.sizes()==at::IntArrayRef({8}) && seq.numel()==1);
    TORCH_CHECK(pages.dim()==2 && pages.size(0)==1 && pages.size(1)>0 && pages.size(1)<=INT_MAX/128);
    auto checked=[&](const T& z,at::ScalarType dtype){
        TORCH_CHECK(z.device()==q.device() && z.scalar_type()==dtype && z.is_contiguous());
        return static_cast<uint8_t*>(z.data_ptr());
    };
    TORCH_CHECK(cmp.has_value()==cmp_pages.has_value() && (ratio!=0)==cmp.has_value());
    const int maxRows=ratio?512:160;
    auto score=at::empty({tokens,2,8,maxRows},q.options().dtype(at::kFloat));
    auto prob=at::empty({tokens,2,8,maxRows},q.options());
    auto pv=at::empty({tokens,2,8,512},q.options().dtype(at::kFloat));
    auto out=at::empty(q.sizes(),q.options());
    std::array<uint8_t*,17> args={checked(q,at::kBFloat16),static_cast<uint8_t*>(kv.data_ptr()),
        checked(sink,at::kFloat),checked(seq,at::kInt),checked(score,at::kFloat),
        checked(prob,at::kBFloat16),checked(pv,at::kFloat),checked(out,at::kBFloat16),
        checked(pages,at::kInt)};
    TORCH_CHECK(reinterpret_cast<uintptr_t>(args[0])%32==0 && reinterpret_cast<uintptr_t>(args[1])%32==0);
    const int capacity=pages.size(1)*128, physical=kv.size(0), windowStride=kv.stride(0);
    int cpages=0, stride=0;
    if(ratio){
        TORCH_CHECK(tokens==6 && (ratio==1 || ratio==2));
        const auto& z=*cmp;
        TORCH_CHECK(z.dim()==4 && z.size(0)>0 && z.size(0)<=INT_MAX/128 && z.size(1)==128/ratio &&
                    z.size(2)==1 && z.size(3)==512 && z.stride(3)==1 && z.stride(1)==512 &&
                    z.stride(0)>=512*128/ratio && z.stride(0)<=INT_MAX && z.stride(0)%16==0 &&
                    z.device()==q.device() && z.scalar_type()==at::kBFloat16);
        TORCH_CHECK(cmp_pages->dim()==2 && cmp_pages->size(0)==1 && cmp_pages->size(1)>=pages.size(1));
        cpages=z.size(0);
        stride=z.stride(0);
        args[9]=static_cast<uint8_t*>(z.data_ptr());
        args[10]=checked(*cmp_pages,at::kInt);
        TORCH_CHECK(reinterpret_cast<uintptr_t>(args[9])%32==0);
    }
    const bool sparse=indices.has_value();
    TORCH_CHECK(sparse==lengths.has_value());
    TORCH_CHECK(sparse || !previous);
    T gathered;
    if(sparse){
        TORCH_CHECK(ratio!=0 && capacity<=16384 && indices->sizes()==at::IntArrayRef({6,512})
                    && lengths->numel()==6);
        args[11]=checked(*indices,at::kInt);
        if(previous){
            TORCH_CHECK(previous->sizes()==at::IntArrayRef({6,512,512}));
            args[12]=checked(*previous,at::kBFloat16);
            TORCH_CHECK(reinterpret_cast<uintptr_t>(args[12])%32==0);
            args[11]=nullptr; // Reuse only the selected keys. Scores and SWA are per layer.
        }else{
            gathered=at::empty({6,512,512},q.options());
            args[12]=static_cast<uint8_t*>(gathered.data_ptr());
        }
        args[13]=checked(*lengths,at::kInt);
        TORCH_CHECK(reinterpret_cast<uintptr_t>(args[11])%32==0);
    }
    int cs=0,ss=0;
    TORCH_CHECK(cos.has_value()==sin.has_value() && sin.has_value()==lut.has_value());
    if (cos) {
        auto trig=[&](const T& x){
            TORCH_CHECK(x.device()==q.device() && x.scalar_type()==at::kFloat && x.dim()>=2 &&
                        x.size(0)==tokens && x.size(-1)==64 && x.stride(-1)==1 &&
                        x.numel()==tokens*64 && x.stride(0)>=64 && x.stride(0)<=1048576 &&
                        x.stride(0)%8==0 && reinterpret_cast<uintptr_t>(x.data_ptr())%32==0);
            return static_cast<uint8_t*>(x.data_ptr());
        };
        args[14]=trig(*cos);
        args[15]=trig(*sin);
        cs=cos->stride(0);
        ss=sin->stride(0);
        TORCH_CHECK(lut->numel()==128 && reinterpret_cast<uintptr_t>(lut->data_ptr())%32==0);
        args[16]=checked(*lut,at::kInt);
    }
    auto stream=c10_npu::getCurrentNPUStream().stream();
    at_npu::native::OpCommand cmd;
    cmd.Name(sparse?"lxr_paged_sparse":ratio?"lxr_paged_prefix":"lxr_paged_swa").SetCustomHandler([=](){
        auto ptrs=args;
        if(sparse)lx_sparse(stream,ratio,capacity,physical,windowStride,cpages,stride,cs,ss,ptrs.data());
        else if(ratio)lx_prefix(stream,ratio,capacity,physical,windowStride,cpages,stride,cs,ss,ptrs.data());
        else lx_paged(stream,tokens,capacity,physical,windowStride,cs,ss,ptrs.data());
        return 0;
    });
    cmd.Run();
    return {out,gathered.defined()?std::optional<T>(gathered):std::nullopt};
}
T window(const T& q, const T& kv, const T& sink, const T& seq, const T& pages,
         const std::optional<T>& cmp,const std::optional<T>& cmp_pages,int64_t ratio,
         const std::optional<T>& indices,const std::optional<T>& lengths,
         const std::optional<T>& cos,const std::optional<T>& sin,const std::optional<T>& lut) {
    return std::get<0>(group(q,kv,sink,seq,pages,cmp,cmp_pages,ratio,indices,lengths,cos,sin,lut,std::nullopt));
}
}
TORCH_LIBRARY(lxr_paged,m) {
    m.def("window(Tensor q, Tensor kv, Tensor sink, Tensor seq, Tensor pages, Tensor? cmp=None, Tensor? cmp_pages=None, int ratio=0, Tensor? indices=None, Tensor? lengths=None, Tensor? cos=None, Tensor? sin=None, Tensor? lut=None) -> Tensor");
    m.impl("window",c10::DispatchKey::PrivateUse1,&window);
    m.def("group(Tensor q, Tensor kv, Tensor sink, Tensor seq, Tensor pages, Tensor? cmp, Tensor? cmp_pages, int ratio, Tensor? indices, Tensor? lengths, Tensor? cos=None, Tensor? sin=None, Tensor? lut=None, Tensor? previous=None) -> (Tensor, Tensor?)");
    m.impl("group",c10::DispatchKey::PrivateUse1,&group);
}
