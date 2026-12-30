// T6 投影直接写入注意力层预先分配的输出。
#include <cstdlib>
#include <torch/library.h>
#include <ATen/ATen.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <dlfcn.h>
namespace {
using Launch = void (*)(void*,void*,void*,void*,uint32_t);
void project(const at::Tensor& x,const at::Tensor& w,at::Tensor dst) {
    TORCH_CHECK(x.dim()==2 && x.size(0)==6 && x.size(1)==1024);
    TORCH_CHECK(w.dim()==1 && w.numel()==1024*5120);
    TORCH_CHECK(dst.dim()==2 && dst.size(0)==6 && dst.size(1)==5120);
    auto stream=c10_npu::getCurrentNPUStream();
    for (const auto& t : {x,w,dst}) {
        TORCH_CHECK(t.device()==x.device() && t.device().index()==stream.device_index());
        TORCH_CHECK(t.is_contiguous() && t.scalar_type()==at::kBFloat16);
        TORCH_CHECK(reinterpret_cast<uintptr_t>(t.data_ptr())%32==0);
    }
    TORCH_CHECK(!dst.is_alias_of(w) && !dst.is_alias_of(x));
    static void* h=[](){
        const char* path=std::getenv("LX_WO8_LIBRARY");
        TORCH_CHECK(path && path[0]=='/', "LX_WO8_LIBRARY must name the loaded kernel library");
        return dlopen(path,RTLD_NOW|RTLD_LOCAL|RTLD_NOLOAD);
    }();
    TORCH_CHECK(h,"Expected Wo_B library already loaded");
    static Launch launch=reinterpret_cast<Launch>(dlsym(h,"lx_wo8b_launch"));
    TORCH_CHECK(launch,"Missing existing Wo_B entrypoint");
    void *s=stream.stream(),*a=x.data_ptr(),*b=w.data_ptr(),*y=dst.data_ptr();
    at_npu::native::OpCommand cmd;
    cmd.Name("lxr_wo214").SetCustomHandler([=](){
        launch(s,a,b,y,6);
        return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
    });
    cmd.Run();
}
}
TORCH_LIBRARY(lxr_wo214,m) {
    m.def("project(Tensor x, Tensor packed, Tensor(a!) dst) -> ()");
    m.impl("project",c10::DispatchKey::PrivateUse1,&project);
}
