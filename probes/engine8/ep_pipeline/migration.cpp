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

extern "C" void launch_plan(void*,U,U,U,int);
extern "C" void run_migrated(void*,U,U,U,U,U,U,U,U,U,U,U,U,U,U,U,U);
extern "C" void exchange(void*,U,U,U,U,U,U,int);

std::vector<T> apply(at::TensorList xs, int64_t layer) {
    TORCH_CHECK(xs.size()==12 && layer>=0 && layer<40);
    auto x=xs[0];
    auto stream=c10_npu::getCurrentNPUStream();
    TORCH_CHECK(stream.device_index()==x.device().index());
    auto arg=[&](int i,at::ScalarType dtype,at::IntArrayRef dims,bool nd=true){
        auto a=xs[i];
        TORCH_CHECK(a.device()==x.device() && a.scalar_type()==dtype && a.sizes()==dims && a.is_contiguous());
        TORCH_CHECK(uintptr_t(a.data_ptr())%32==0 && at_npu::native::FormatHelper::IsBaseFormatType(a)==nd);
        return ptr(a);
    };
    auto q=arg(0,at::kChar,{6,H}),s=arg(1,at::kFloat,{6}),ids=arg(2,at::kInt,{48});
    auto w=arg(3,at::kInt,{48,H,2*I/8},false),dw=arg(4,at::kInt,{48,I,H/8},false);
    auto a=arg(5,at::kChar,{3,H*I}),b=arg(6,at::kChar,{3,I*H/2});
    auto sw=arg(7,at::kLong,{51,2*I}),ds=arg(8,at::kLong,{51,H}),bias=arg(9,at::kFloat,{51,2*I});
    auto cfg=arg(10,at::kInt,{8}),table=arg(11,at::kLong,{16});
    auto temp=at::empty({64},xs[2].options());
    auto work=ptr(temp);
    auto idx=at::empty({36},xs[2].options()),tags=at::empty_like(idx);
    auto raw=at::empty({51,12,2*I},x.options().dtype(at::kHalf));
    auto mid=at::empty({36,I},x.options());
    auto sm=at::empty({36},xs[1].options());
    auto out=at::empty({72,H},raw.options());
    auto j=ptr(idx),p=ptr(tags),r=ptr(raw),m=ptr(mid),t=ptr(sm),y=ptr(out);
    void* st=stream.stream();
    at_npu::native::OpCommand cmd;
    cmd.Name("ep8_migrated").SetCustomHandler([=](){
        launch_plan(st,ids,work,cfg,0);
        run_migrated(st,q,work,w,sw,r,p,bias,s,m,t,j,dw,ds,y,a,b);
        exchange(st,y,t,work+48*4,table,cfg,nullptr,layer);
        return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
    });
    cmd.Run();
    return {mid,sm,idx,tags,out};
}
}
TORCH_LIBRARY(lxr_migrate,m) {
    m.def("apply(Tensor[] inputs, int layer) -> Tensor[]");
    m.impl("apply",c10::DispatchKey::PrivateUse1,&apply);
}
