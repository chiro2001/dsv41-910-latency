// Queue-aware T6/T5 TP8 W4A8 projections. The three calls preserve the engine's
// shared-expert event boundaries. No communication is issued here.
#include <torch/library.h>
#include <ATen/ATen.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>

namespace {
using at::Tensor;
using Ptr=uint8_t*;
#ifdef LX_DRAFT5
constexpr int Tokens=5, Experts=128, Slots=Tokens*3;
#define nz8_quant nz5_quant
#define nz8_up nz5_up
#define nz8_act nz5_act
#define nz8_down nz5_down
#define tokdown nz5_pad
#define nz8_sum_fused nz5_sum_fused
#define LX_NAME "lxr_nz5_"
#else
constexpr int Tokens=6, Experts=384, Slots=Tokens*6;
#define LX_NAME "lxr_nz8_"
#endif
extern "C" void nz8_quant(void*,Ptr,Ptr,Ptr,int);
extern "C" void nz8_up(void*,Ptr,Ptr,Ptr,Ptr,Ptr,int);
#ifdef LX_SHARD_RESIDENT
extern "C" void nz_resident(void*,Ptr,Ptr,Ptr,Ptr,Ptr,int);
static_assert(Tokens == 6 && Experts == 384);
#endif
extern "C" void nz8_act(void*,Ptr,Ptr,Ptr,Ptr,Ptr,Ptr);
extern "C" void nz8_down(void*,Ptr,Ptr,Ptr,Ptr,Ptr,int);
extern "C" void tokdown(void*,Ptr,Ptr,Ptr,Ptr,Ptr,int);
extern "C" void nz8_sum_fused(void*,Ptr,Ptr,Ptr,Ptr,Ptr,Ptr,Ptr);
#if defined(LX_CORE20) || defined(LX_SIDE6)
static_assert(Tokens == 6 && Experts == 384);
extern "C" void nz_tri(void*,Ptr,Ptr,Ptr,Ptr,Ptr,int);
extern "C" void tri_down(void*,Ptr,Ptr,Ptr,Ptr,Ptr,int);
#endif

Ptr ptr(const Tensor& x) { return static_cast<Ptr>(x.data_ptr()); }

Ptr arg(const Tensor& x,const Tensor& a,at::ScalarType type,int64_t count) {
    TORCH_CHECK(a.device()==x.device() && a.is_contiguous() && a.scalar_type()==type);
    TORCH_CHECK(a.numel()==count && reinterpret_cast<uintptr_t>(a.data_ptr())%32==0);
    return ptr(a);
}

std::tuple<Tensor,Tensor> quantize(const Tensor& x,int64_t qmode) {
    TORCH_CHECK(qmode>=0 && qmode<3);
    auto i=arg(x,x,at::kBFloat16,Tokens*5120);
    auto q=at::empty({Tokens,5120},x.options().dtype(at::kChar));
    auto sx=at::empty({Tokens},x.options().dtype(at::kFloat));
    auto a=ptr(q), z=ptr(sx);
    auto stream=c10_npu::getCurrentNPUStream().stream();
    at_npu::native::OpCommand cmd;
    cmd.Name(LX_NAME "reference_quant").SetCustomHandler([=](){
        nz8_quant(stream,i,a,z,qmode);
        return 0;
    });
    cmd.Run();
    return {q,sx};
}
std::tuple<Tensor,Tensor> up(const Tensor& x,const Tensor& ids,const Tensor& w,
                            const Tensor& sc,const Tensor& bias,int64_t qmode,int64_t mode,
                            const std::optional<Tensor>& bits,const std::optional<Tensor>& scale) {
    TORCH_CHECK(qmode>=0 && qmode<3 && mode>=0 && mode<32);
#ifdef LX_SHARD_RESIDENT
    TORCH_CHECK(qmode==1 && mode==2, "Resident probe expects TP8 K320 main modes");
#endif
    TORCH_CHECK(w.sizes()==at::IntArrayRef({Experts,5120,72}));
    TORCH_CHECK(x.sizes()==at::IntArrayRef({Tokens,5120}));
    auto i=arg(x,x,at::kBFloat16,Tokens*5120), tags=arg(x,ids,at::kInt,Slots);
    auto weight=arg(x,w,at::kInt,Experts*5120*72), scales=arg(x,sc,at::kLong,Experts*576);
    auto b=arg(x,bias,at::kFloat,Experts*576);
    TORCH_CHECK(bits.has_value()==scale.has_value());
    const bool ready=bits.has_value();
    TORCH_CHECK(!ready || (Tokens==6 && qmode==1 &&
                bits->sizes()==at::IntArrayRef({Tokens,5120}) && scale->sizes()==at::IntArrayRef({Tokens})));
    auto q=ready ? *bits : at::empty({Tokens,5120},x.options().dtype(at::kChar));
    auto sx=ready ? *scale : at::empty({Tokens},x.options().dtype(at::kFloat));
    arg(x,q,at::kChar,Tokens*5120);
    arg(x,sx,at::kFloat,Tokens);
    auto raw=at::empty({2*Slots,576},x.options().dtype(at::kHalf));
    auto mid=at::empty({Slots,320},q.options());
    auto sm=at::empty({Slots},sx.options());
    auto a=ptr(q), z=ptr(sx), r=ptr(raw), m=ptr(mid), s=ptr(sm);
    auto stream=c10_npu::getCurrentNPUStream().stream();
    at_npu::native::OpCommand cmd;
    cmd.Name(LX_NAME "up").SetCustomHandler([=](){
        if(!ready) nz8_quant(stream,i,a,z,qmode);
#if defined(LX_CORE20) || defined(LX_SIDE6)
        nz_tri(stream,a,tags,weight,scales,r,32);
#elif defined(LX_SHARD_RESIDENT)
        nz_resident(stream,a,tags,weight,scales,r,12);
#else
        nz8_up(stream,a,tags,weight,scales,r,mode);
#endif
        nz8_act(stream,r,tags,b,z,m,s);
        return 0;
    });
    cmd.Run();
    return {mid,sm};
}

Tensor down(const Tensor& mid,const Tensor& ids,const Tensor& w,const Tensor& sc,int64_t mode) {
    TORCH_CHECK(w.dim()==3 && w.size(0)==Experts && w.size(2)==640);
    auto k=w.size(1);
    TORCH_CHECK((k==288 || k==320) && mode>=0 && mode<16);
#ifdef LX_CORE20
    TORCH_CHECK(k==320 && mode==3, "20-core W2 requires the T6 K320 worker");
#endif
    auto x=arg(mid,mid,at::kChar,Slots*320), tags=arg(mid,ids,at::kInt,Slots);
    auto weight=arg(mid,w,at::kInt,Experts*k*640), scales=arg(mid,sc,at::kLong,Experts*5120);
    auto out=at::empty({2*Slots,5120},mid.options().dtype(at::kHalf));
    auto y=ptr(out);
    auto stream=c10_npu::getCurrentNPUStream().stream();
    at_npu::native::OpCommand cmd;
    cmd.Name(LX_NAME "down").SetCustomHandler([=](){
#ifdef LX_CORE20
        tri_down(stream,x,tags,weight,scales,y,10);
#else
        if(k==288)nz8_down(stream,x,tags,weight,scales,y,mode);
        else tokdown(stream,x,tags,weight,scales,y,mode);
#endif
        return 0;
    });
    cmd.Run();
    return out;
}

Tensor combine(const Tensor& raw,const Tensor& bias,const Tensor& scales,const Tensor& ids,const Tensor& weights,
               const std::optional<Tensor>& shared) {
    auto x=arg(raw,raw,at::kHalf,2*Slots*5120), b=arg(raw,bias,at::kFloat,Experts*5120);
    auto s=arg(raw,scales,at::kFloat,Slots), tags=arg(raw,ids,at::kInt,Slots);
    auto p=arg(raw,weights,at::kFloat,Slots);
    if(shared) {
        TORCH_CHECK(shared->dim()==2 && shared->size(0)==Tokens && shared->size(1)==5120);
    }
    auto other=shared ? arg(raw,*shared,at::kBFloat16,Tokens*5120) : nullptr;
    auto out=at::empty({Tokens,5120},raw.options().dtype(at::kBFloat16));
    auto y=ptr(out);
    auto stream=c10_npu::getCurrentNPUStream().stream();
    at_npu::native::OpCommand cmd;
    cmd.Name(LX_NAME "combine").SetCustomHandler([=](){
        nz8_sum_fused(stream,x,b,s,tags,p,y,other);
        return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
    });
    cmd.Run();
    return out;
}
}
#ifdef LX_DRAFT5
TORCH_LIBRARY(lxr_nz5,m) {
#else
TORCH_LIBRARY(lxr_nz8,m) {
#endif
    m.def("up(Tensor x, Tensor ids, Tensor w, Tensor sc, Tensor bias, int qmode, int mode, Tensor? bits=None, Tensor? scale=None) -> (Tensor, Tensor)");
    m.def("quantize(Tensor x, int qmode) -> (Tensor, Tensor)");
    m.impl("quantize",c10::DispatchKey::PrivateUse1,&quantize);
    m.def("down(Tensor mid, Tensor ids, Tensor w, Tensor sc, int mode) -> Tensor");
    m.def("combine(Tensor raw, Tensor bias, Tensor scales, Tensor ids, Tensor weights, Tensor? shared=None) -> Tensor");
    m.impl("up",c10::DispatchKey::PrivateUse1,&up);
    m.impl("down",c10::DispatchKey::PrivateUse1,&down);
    m.impl("combine",c10::DispatchKey::PrivateUse1,&combine);
}
