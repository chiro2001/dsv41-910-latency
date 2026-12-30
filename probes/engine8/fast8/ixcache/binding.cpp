#include <torch/library.h>
#include <ATen/ATen.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <array>
namespace {
using T=at::Tensor;
using U=uint8_t*;
extern "C" void ixcache(void*,U*,int*);
std::tuple<T,T,T,T,T> publish(const T& x,const T& w,const T& latent,const T& c,const T& s,const T& lut,
    const T& islot,const T& lslot,const T& key_cache,const T& scale_cache,const T& cache,int64_t mode){
    TORCH_CHECK(mode>=0 && mode<=3 && x.sizes()==at::IntArrayRef({6,128}) && x.is_contiguous());
    TORCH_CHECK(w.numel()==128 && w.is_contiguous());
    TORCH_CHECK(latent.sizes()==at::IntArrayRef({6,512}) && latent.is_contiguous());
    for(auto t:{islot,lslot}){
        TORCH_CHECK(t.sizes()==at::IntArrayRef({6,2}) && (t.scalar_type()==at::kLong || t.scalar_type()==at::kInt) && t.is_contiguous());
    }
    for(auto t:{c,s}){
        TORCH_CHECK(t.numel()==384 && t.size(0)==6 && t.size(-1)==64 && t.stride(-1)==1 && t.stride(0)>=64 && t.stride(0)<(1<<20));
    }
    TORCH_CHECK(lut.numel()==128 && lut.is_contiguous());
    const int rows=key_cache.size(1);
    TORCH_CHECK(rows==64 || rows==128);
    auto ck=[&](T t,int width){
        TORCH_CHECK(t.size(0)>0 && t.size(0)<65536 && t.dim()==4 && t.size(1)==rows && t.size(2)==1 && t.size(3)==width);
        TORCH_CHECK(t.stride(3)==1 && t.stride(1)==width && t.stride(0)>=width*rows && t.stride(0)<(1<<26));
    };
    ck(key_cache,128);ck(scale_cache,1);ck(cache,512);
    TORCH_CHECK(key_cache.size(0)==scale_cache.size(0));
    auto ptr=[&](const T& t,at::ScalarType dtype){
        TORCH_CHECK(t.scalar_type()==dtype && t.device()==x.device());
        return reinterpret_cast<U>(t.data_ptr());
    };
    auto nm=at::empty_like(x),rot=at::empty_like(x);
    auto i=at::empty(x.sizes(),x.options().dtype(at::kChar));
    auto f=at::empty({6,1},x.options().dtype(at::kHalf));
    auto y=at::empty_like(latent);
    std::array<U,16> args{
        ptr(x,at::kBFloat16),ptr(w,at::kBFloat16),ptr(latent,at::kBFloat16),ptr(c,at::kFloat),ptr(s,at::kFloat),ptr(lut,at::kInt),
        ptr(islot,islot.scalar_type()),ptr(lslot,lslot.scalar_type()),ptr(key_cache,at::kChar),ptr(scale_cache,at::kHalf),ptr(cache,at::kBFloat16),
        ptr(nm,at::kBFloat16),ptr(rot,at::kBFloat16),ptr(i,at::kChar),ptr(f,at::kHalf),ptr(y,at::kBFloat16)};
    std::array<int,11> params{int(c.stride(0)),int(s.stride(0)),int(islot.element_size()),int(lslot.element_size()),int(key_cache.size(0)),int(cache.size(0)),rows,
        int(key_cache.stride(0)),int(scale_cache.stride(0)),int(cache.stride(0)),int(mode)};
    auto stream=c10_npu::getCurrentNPUStream().stream();
    at_npu::native::OpCommand cmd;
    cmd.Name("lx_cache6").SetCustomHandler([=](){
        auto a=args;auto p=params;ixcache(stream,a.data(),p.data());return 0;
    });
    cmd.Run();
    return {nm,rot,i,f,y};
}
}
TORCH_LIBRARY(lx_cache6,m) {
    m.def("publish(Tensor x,Tensor w,Tensor latent,Tensor c,Tensor s,Tensor lut,Tensor islot,Tensor lslot,Tensor(a!) key_cache,Tensor(b!) scale_cache,Tensor(c!) cache,int mode) -> (Tensor,Tensor,Tensor,Tensor,Tensor)");
    m.impl("publish",c10::DispatchKey::PrivateUse1,&publish);
}
