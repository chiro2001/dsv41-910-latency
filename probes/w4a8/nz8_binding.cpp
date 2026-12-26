// Queue-aware T6 TP8 W4A8 projections. The three calls preserve the engine's
// shared-expert event boundaries. No communication is issued here.
#include <torch/library.h>
#include <ATen/ATen.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>

namespace {
using at::Tensor;
using Ptr=uint8_t*;
extern "C" void nz8_quant(void*,Ptr,Ptr,Ptr,int);
extern "C" void nz8_up(void*,Ptr,Ptr,Ptr,Ptr,Ptr,int);
extern "C" void nz8_act(void*,Ptr,Ptr,Ptr,Ptr,Ptr,Ptr);
extern "C" void nz8_down(void*,Ptr,Ptr,Ptr,Ptr,Ptr,int);
extern "C" void tokdown(void*,Ptr,Ptr,Ptr,Ptr,Ptr,int);
extern "C" void nz8_sum(void*,Ptr,Ptr,Ptr,Ptr,Ptr,Ptr);

Ptr ptr(const Tensor& x) { return static_cast<Ptr>(x.data_ptr()); }

Ptr arg(const Tensor& x,const Tensor& a,at::ScalarType type,int64_t count) {
    TORCH_CHECK(a.device()==x.device() && a.is_contiguous() && a.scalar_type()==type);
    TORCH_CHECK(a.numel()==count && reinterpret_cast<uintptr_t>(a.data_ptr())%32==0);
    return ptr(a);
}

std::tuple<Tensor,Tensor> up(const Tensor& x,const Tensor& ids,const Tensor& w,
                            const Tensor& sc,const Tensor& bias,int64_t qmode,int64_t mode) {
    TORCH_CHECK(qmode>=0 && qmode<3 && mode>=0 && mode<32);
    TORCH_CHECK(w.sizes()==at::IntArrayRef({384,5120,72}));
    TORCH_CHECK(x.sizes()==at::IntArrayRef({6,5120}));
    auto i=arg(x,x,at::kBFloat16,6*5120), tags=arg(x,ids,at::kInt,36);
    auto weight=arg(x,w,at::kInt,384*5120*72), scales=arg(x,sc,at::kLong,384*576);
    auto b=arg(x,bias,at::kFloat,384*576);
    auto q=at::empty({6,5120},x.options().dtype(at::kChar));
    auto sx=at::empty({6},x.options().dtype(at::kFloat));
    auto raw=at::empty({72,576},x.options().dtype(at::kHalf));
    auto mid=at::empty({36,320},q.options());
    auto sm=at::empty({36},sx.options());
    auto a=ptr(q), z=ptr(sx), r=ptr(raw), m=ptr(mid), s=ptr(sm);
    auto stream=c10_npu::getCurrentNPUStream().stream();
    at_npu::native::OpCommand cmd;
    cmd.Name("lxr_nz8_up").SetCustomHandler([=](){
        nz8_quant(stream,i,a,z,qmode);
        nz8_up(stream,a,tags,weight,scales,r,mode);
        nz8_act(stream,r,tags,b,z,m,s);
        return 0;
    });
    cmd.Run();
    return {mid,sm};
}

Tensor down(const Tensor& mid,const Tensor& ids,const Tensor& w,const Tensor& sc,int64_t mode) {
    TORCH_CHECK(w.dim()==3 && w.size(0)==384 && w.size(2)==640);
    auto k=w.size(1);
    TORCH_CHECK((k==288 || k==320) && mode>=0 && mode<16);
    auto x=arg(mid,mid,at::kChar,36*320), tags=arg(mid,ids,at::kInt,36);
    auto weight=arg(mid,w,at::kInt,384*k*640), scales=arg(mid,sc,at::kLong,384*5120);
    auto out=at::empty({72,5120},mid.options().dtype(at::kHalf));
    auto y=ptr(out);
    auto stream=c10_npu::getCurrentNPUStream().stream();
    at_npu::native::OpCommand cmd;
    cmd.Name("lxr_nz8_down").SetCustomHandler([=](){
        if(k==288)nz8_down(stream,x,tags,weight,scales,y,mode);
        else tokdown(stream,x,tags,weight,scales,y,mode);
        return 0;
    });
    cmd.Run();
    return out;
}

Tensor combine(const Tensor& raw,const Tensor& bias,const Tensor& scales,const Tensor& ids,const Tensor& weights) {
    auto x=arg(raw,raw,at::kHalf,72*5120), b=arg(raw,bias,at::kFloat,384*5120);
    auto s=arg(raw,scales,at::kFloat,36), tags=arg(raw,ids,at::kInt,36);
    auto p=arg(raw,weights,at::kFloat,36);
    auto out=at::empty({6,5120},raw.options().dtype(at::kBFloat16));
    auto y=ptr(out);
    auto stream=c10_npu::getCurrentNPUStream().stream();
    at_npu::native::OpCommand cmd;
    cmd.Name("lxr_nz8_combine").SetCustomHandler([=](){
        nz8_sum(stream,x,b,s,tags,p,y);
        return 0;
    });
    cmd.Run();
    return out;
}
}
TORCH_LIBRARY(lxr_nz8,m) {
    m.def("up(Tensor x, Tensor ids, Tensor w, Tensor sc, Tensor bias, int qmode, int mode) -> (Tensor, Tensor)");
    m.def("down(Tensor mid, Tensor ids, Tensor w, Tensor sc, int mode) -> Tensor");
    m.def("combine(Tensor raw, Tensor bias, Tensor scales, Tensor ids, Tensor weights) -> Tensor");
    m.impl("up",c10::DispatchKey::PrivateUse1,&up);
    m.impl("down",c10::DispatchKey::PrivateUse1,&down);
    m.impl("combine",c10::DispatchKey::PrivateUse1,&combine);
}
