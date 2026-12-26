// Queue-aware T5/T6 TP8 projection on an existing torch_npu stream.
#include <torch/library.h>
#include <ATen/ATen.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>

namespace {
extern "C" void lx_wo8c_launch(void*,void*,void*,void*,uint32_t);
extern "C" void lx_wo8d_launch(void*,void*,void*,void*,uint32_t);
extern "C" void lx_wo8b_launch(void*,void*,void*,void*,uint32_t);

at::Tensor project(const at::Tensor& input,const at::Tensor& packed,bool down, bool ordered) {
    TORCH_CHECK(!down || !ordered);
    TORCH_CHECK(input.dim()==2 && packed.dim()==1);
    const auto t=input.size(0);
    const int64_t k=down ? 1024 : 4096, n=down ? 5120 : 1024;
    TORCH_CHECK((t==5 || t==6) && input.size(1)==k && packed.numel()==k*n);
    TORCH_CHECK(input.device()==packed.device());
    for(const auto& x : {input,packed}){
        TORCH_CHECK(x.is_contiguous() && x.scalar_type()==at::kBFloat16);
        TORCH_CHECK(reinterpret_cast<uintptr_t>(x.data_ptr())%32==0);
    }
    auto output=at::empty({t,n},input.options());
    auto stream=c10_npu::getCurrentNPUStream().stream();
    void *x=input.data_ptr(),*b=packed.data_ptr(),*y=output.data_ptr();
    at_npu::native::OpCommand cmd;
    cmd.Name(down ? "lxr_wo8b" : (ordered ? "lxr_wo8d" : "lxr_wo8c")).SetCustomHandler([=](){
        if(down)lx_wo8b_launch(stream,x,b,y,t);
        else if(ordered)lx_wo8d_launch(stream,x,b,y,t);
        else lx_wo8c_launch(stream,x,b,y,t);
        return 0;
    });
    cmd.Run();
    return output;
}
}
TORCH_LIBRARY(lxr_wo8,m) {
    m.def("project(Tensor input, Tensor packed, bool down, bool ordered) -> Tensor");
    m.impl("project",c10::DispatchKey::PrivateUse1,&project);
}
