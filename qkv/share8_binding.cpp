// Stream-ordered Ascend C launches for the replicated-input, TP8 W8A8 MLP.
#include <torch/library.h>
#include <ATen/ATen.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>

namespace {
extern "C" void shared_up(void*,uint8_t*,uint8_t*,uint8_t*,int,int);
extern "C" void shared_down(void*,int,int,uint8_t**);
extern "C" void shared_down_add(void*,int,int,uint8_t**);
uint8_t* checked(const at::Tensor &v,const at::Tensor &ref,at::ScalarType dtype,int64_t count) {
    TORCH_CHECK(v.device()==ref.device() && v.scalar_type()==dtype && v.numel()==count);
    TORCH_CHECK(v.is_contiguous() && reinterpret_cast<uintptr_t>(v.data_ptr())%32==0);
    return static_cast<uint8_t*>(v.data_ptr());
}
at::Tensor up(const at::Tensor& input,const at::Tensor& weight,int64_t mode) {
    const int t=input.size(0);
    TORCH_CHECK((t==5||t==6) && input.dim()==2 && input.size(1)==5120);
    TORCH_CHECK(mode==1 || mode==3 || mode==7 || mode==11 || (t==6 && (mode==15 || mode==17)));
    int width=(mode<6 || mode>=15)?32:mode<10?48:64;
    TORCH_CHECK(weight.dim()==4 && weight.size(0)==576/width && weight.size(1)==160 &&
                weight.size(2)==width && weight.size(3)==32);
    auto output=at::empty({t,576},input.options().dtype(at::kInt));
    auto x=checked(input,input,at::kChar,t*5120);
    auto w=checked(weight,input,at::kChar,5120*576);
    auto y=checked(output,input,at::kInt,t*576);
    auto stream=c10_npu::getCurrentNPUStream().stream();
    at_npu::native::OpCommand cmd;
    cmd.Name("lxr_share8_up").SetCustomHandler([=](){
        shared_up(stream,x,w,y,t,mode);
        return 0;
    });
    cmd.Run();
    return output;
}
at::Tensor down(const at::Tensor& act,const at::Tensor& weight,const at::Tensor& ws,
                const at::Tensor& xs,int64_t mode,const std::optional<at::Tensor>& routed) {
    const int t=act.size(0);
    TORCH_CHECK((t==5||t==6) && act.dim()==2 && act.size(1)==288 &&
                (mode==1||mode==3||(t==6 && !routed && (mode==5||mode==7))));
    TORCH_CHECK(weight.dim()==4 && weight.size(0)==20 && weight.size(1)==9 &&
                weight.size(2)==256 && weight.size(3)==32);
    auto raw=at::empty({t,5120},act.options().dtype(at::kInt));
    auto output=at::empty({t,5120},act.options().dtype(at::kBFloat16));
    auto a=checked(act,act,at::kChar,t*288);
    auto b=checked(weight,act,at::kChar,288*5120);
    auto c=checked(ws,act,at::kBFloat16,5120);
    auto d=checked(xs,act,at::kFloat,t);
    auto e=checked(raw,act,at::kInt,t*5120);
    uint8_t* residual=nullptr;
    if(routed){
        TORCH_CHECK(routed->sizes()==output.sizes());
        residual=checked(*routed,act,at::kBFloat16,t*5120);
    }
    auto f=checked(output,act,at::kBFloat16,t*5120);
    auto stream=c10_npu::getCurrentNPUStream().stream();
    at_npu::native::OpCommand cmd;
    cmd.Name("lxr_share8_down").SetCustomHandler([=](){
        uint8_t* args[]={a,b,c,d,e,f,residual};
        if(residual) shared_down_add(stream,t,mode,args);
        else shared_down(stream,t,mode,args);
        return 0;
    });
    cmd.Run();
    return output;
}
}
TORCH_LIBRARY(lxr_share8,m) {
    m.def("up(Tensor input, Tensor packed, int mode) -> Tensor");
    m.def("down(Tensor act, Tensor packed, Tensor ws, Tensor xs, int mode, Tensor? routed=None) -> Tensor");
    m.impl("up",c10::DispatchKey::PrivateUse1,&up);
    m.impl("down",c10::DispatchKey::PrivateUse1,&down);
}
