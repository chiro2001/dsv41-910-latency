#include <torch/library.h>
#include <ATen/ATen.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
namespace {
using U=uint8_t*;
using T=at::Tensor;
extern "C" void ix_fetch(void*,U*,int*);
void gather(const T& kv,const T& idx,const T& ct,const T& out,const T& seq,const T& counts,int64_t cap,int64_t ratio,int64_t mode){
    TORCH_CHECK(ratio==1 || ratio==2);
    TORCH_CHECK(mode>=0&&mode<=6&&cap>=128&&cap<=1048576&&cap%128==0);
    auto batch=seq.numel();
    TORCH_CHECK(batch==1||batch==2||batch==4||batch==8);
    TORCH_CHECK(mode|| (cap==8192 && batch==1));
    int b=batch;
    TORCH_CHECK(kv.dim()==3&&kv.size(0)>0&&kv.size(0)<=65536&&kv.size(1)==128/ratio&&kv.size(2)==512);
    TORCH_CHECK(kv.stride(2)==1&&kv.stride(1)==512&&kv.stride(0)>=512*128/ratio&&kv.stride(0)<(1<<26));
    TORCH_CHECK(kv.scalar_type()==at::kBFloat16&&out.scalar_type()==at::kBFloat16&&kv.device()==out.device());
    TORCH_CHECK(out.is_contiguous() && out.sizes()==at::IntArrayRef({6*b,512,512}));
    TORCH_CHECK(idx.sizes()==at::IntArrayRef({6*b,512}) && counts.numel()==6*b);
    TORCH_CHECK(ct.dim()==2&&ct.size(0)==b&&ct.size(1)>=cap/128&&ct.stride(0)<=(1<<16));
    for(auto z:{idx,ct,seq,counts})TORCH_CHECK(z.device()==kv.device() && z.is_contiguous() && z.scalar_type()==at::kInt);
    auto ptr=[](const T& a){return reinterpret_cast<U>(a.data_ptr());};
    std::array<U,6> data{ptr(kv),ptr(idx),ptr(ct),ptr(out),ptr(seq),ptr(counts)};
    std::array<int,7> options{b,int(cap),int(kv.size(0)),int(kv.stride(0)),int(ct.stride(0)),int(mode),int(ratio)};
    auto s=c10_npu::getCurrentNPUStream().stream();
    at_npu::native::OpCommand cmd;
    cmd.Name("lxr_ix_fetch").SetCustomHandler([=]() -> int {
        auto a=data;auto p=options;ix_fetch(s,a.data(),p.data());return 0;
    });
    cmd.Run();
}
}
TORCH_LIBRARY(lxr_ix_fetch,m){
    m.def("gather(Tensor kv,Tensor idx,Tensor table,Tensor(a!) out,Tensor seq,Tensor counts,int cap,int ratio,int mode) -> ()");
    m.impl("gather",c10::DispatchKey::PrivateUse1,&gather);
}
