// Stream-ordered Ascend C launches for the replicated-input, TP8 W8A8 MLP.
#include <torch/library.h>
#include <ATen/ATen.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>

namespace {
extern "C" void share84(void*,uint8_t*,uint8_t*,uint8_t*,uint8_t*,uint8_t*,uint8_t*,uint32_t);
uint8_t* checked(const at::Tensor &v,const at::Tensor &ref,at::ScalarType dtype,int64_t count) {
    TORCH_CHECK(v.device()==ref.device() && v.scalar_type()==dtype && v.numel()==count);
    TORCH_CHECK(v.is_contiguous() && reinterpret_cast<uintptr_t>(v.data_ptr())%32==0);
    return static_cast<uint8_t*>(v.data_ptr());
}
#ifdef LX_SHARED_PAIR
extern "C" void upper85(void*,uint8_t*,uint8_t*,uint8_t*,uint32_t);
at::Tensor up(const at::Tensor& act,const at::Tensor& weight,int64_t mode) {
    TORCH_CHECK(act.dim()==2 && act.size(0)==6 && act.size(1)==5120 && (mode==7 || mode==12));
    TORCH_CHECK(weight.dim()==4 && weight.size(0)==18 && weight.size(1)==160 &&
                weight.size(2)==32 && weight.size(3)==32);
    auto output=at::empty({6,576},act.options().dtype(at::kInt));
    auto a=checked(act,act,at::kChar,6*5120);
    auto b=checked(weight,act,at::kChar,5120*576);
    auto c=checked(output,act,at::kInt,6*576);
    auto stream=c10_npu::getCurrentNPUStream().stream();
    at_npu::native::OpCommand cmd;
    cmd.Name("lxr_d84_up").SetCustomHandler([=](){
        upper85(stream,a,b,c,static_cast<uint32_t>(mode));
        return 0;
    });
    cmd.Run();
    return output;
}
#endif
at::Tensor down(const at::Tensor& act,const at::Tensor& weight,const at::Tensor& ws,
                const at::Tensor& xs,int64_t mode) {
    constexpr int t=6;
    TORCH_CHECK(act.dim()==2 && act.size(0)==t && act.size(1)==288 && mode>=1 && mode<=10);
    TORCH_CHECK(weight.dim()==4 && weight.size(0)==20 && weight.size(1)==9 &&
                weight.size(2)==256 && weight.size(3)==32);
    auto raw=at::empty({t,5120},act.options().dtype(at::kInt));
    auto output=at::empty({t,5120},act.options().dtype(at::kBFloat16));
    auto a=checked(act,act,at::kChar,t*288);
    auto b=checked(weight,act,at::kChar,288*5120);
    auto c=checked(ws,act,at::kBFloat16,5120);
    auto d=checked(xs,act,at::kFloat,t);
    auto e=checked(raw,act,at::kInt,t*5120);
    auto f=checked(output,act,at::kBFloat16,t*5120);
    auto stream=c10_npu::getCurrentNPUStream().stream();
    at_npu::native::OpCommand cmd;
    cmd.Name("lxr_d84_down").SetCustomHandler([=](){
        share84(stream,a,b,c,d,e,f,static_cast<uint32_t>(mode));
        return 0;
    });
    cmd.Run();
    return output;
}
}
TORCH_LIBRARY(lxr_d84,m) {
#ifdef LX_SHARED_PAIR
    m.def("up(Tensor act, Tensor packed, int mode) -> Tensor");
    m.impl("up",c10::DispatchKey::PrivateUse1,&up);
#endif
    m.def("down(Tensor act, Tensor packed, Tensor ws, Tensor xs, int mode) -> Tensor");
    m.impl("down",c10::DispatchKey::PrivateUse1,&down);
}
