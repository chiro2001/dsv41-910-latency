// Experimental 910C dummy-only peer path. Install after the 24-Cube bitmap hook.
#include <ATen/ATen.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <torch_npu/csrc/framework/FormatHelper.h>

namespace {
using T = at::Tensor;
using U = uint8_t*;
constexpr int H=5120, I=2304;
U ptr(const T& a){ return static_cast<U>(a.data_ptr()); }

extern "C" void pair109(void*,U,U,U,U,U,U,U,U,U,U,U,U,U,U,U,U,unsigned,unsigned,unsigned);
std::vector<T> apply(at::TensorList xs,int64_t layer,int64_t incoming,int64_t outgoing,int64_t rank,int64_t prefetch) {
    TORCH_CHECK(prefetch==0);
    TORCH_CHECK(xs.size()==8 && layer>=0 && layer<40 && rank>=0 && rank<8 && incoming && outgoing);
    auto x=xs[0];
    auto stream=c10_npu::getCurrentNPUStream();
    TORCH_CHECK(stream.device_index()==x.device().index());
    auto arg=[&](int i,at::ScalarType dtype,at::IntArrayRef dims,bool nd=true){
        auto a=xs[i];
        TORCH_CHECK(a.device()==x.device() && a.scalar_type()==dtype && a.sizes()==dims && a.is_contiguous());
        TORCH_CHECK(uintptr_t(a.data_ptr())%32==0 && at_npu::native::FormatHelper::IsBaseFormatType(a)==nd);
        return ptr(a);
    };
    auto q=arg(0,at::kChar,{6,H}),s=arg(1,at::kFloat,{6}),ids=arg(2,at::kInt,{136});

    auto w=arg(3,at::kInt,{48,H,2*I/8},false);
    auto helper=arg(4,at::kChar,{144,H*I/4});
    auto sw=arg(5,at::kLong,{192,I/2}),bias=arg(6,at::kFloat,{192,I/2});
    auto state=arg(7,at::kInt,{40,36,32});
    auto work=ids+48*4;
    auto idx=at::empty({36},xs[2].options()),tags=at::empty_like(idx);
    auto raw=at::empty({96,12,I},x.options().dtype(at::kHalf));
    auto mid=at::empty({36,I},x.options());
    auto sm=at::empty({36},xs[1].options());
    auto j=ptr(idx),p=ptr(tags),r=ptr(raw),m=ptr(mid),t=ptr(sm);
    void* st=stream.stream();
    at_npu::native::OpCommand cmd;
    cmd.Name("ep8_pair109").SetCustomHandler([=](){
        pair109(st,q,ids,work,w,helper,sw,r,p,bias,s,m,t,j,reinterpret_cast<U>(incoming),reinterpret_cast<U>(outgoing),state,rank,layer,prefetch);
        return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
    });
    cmd.Run();
    return {mid,sm,idx,tags};
}
}
TORCH_LIBRARY(lxr_pair109,m) {
    m.def("apply(Tensor[] inputs, int layer, int incoming, int outgoing, int rank, int prefetch) -> Tensor[]");
    m.impl("apply",c10::DispatchKey::PrivateUse1,&apply);
}
