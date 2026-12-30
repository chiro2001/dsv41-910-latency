// In-place graph sum for eight-rank BF16 T6/T5 hidden states.
#include <torch/library.h>
#include <ATen/ATen.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <array>
#include <vector>
using T = at::Tensor;
using U = uint8_t*;
extern "C" void run(void*,U,U,U,U,int,int,int,int);
namespace {
void scatter(T x,const T& table,T state, int64_t rank) {
    TORCH_CHECK(rank>=0 && rank<8 && x.dim()==2 && (x.size(0)==5 || x.size(0)==6) && x.size(1)==5120 && x.scalar_type()==at::kBFloat16);
    TORCH_CHECK(table.numel()==16 && table.scalar_type()==at::kLong && state.numel()==1024*1024 && state.scalar_type()==at::kByte);
    TORCH_CHECK(x.device()==table.device() && table.device()==state.device() && x.is_contiguous() && table.is_contiguous() && state.is_contiguous());
    const int t=x.size(0);
    U p=(U)x.data_ptr(),b=(U)table.data_ptr(),s=(U)state.data_ptr();
    void* stream=c10_npu::getCurrentNPUStream().stream();
    at_npu::native::OpCommand cmd;
    cmd.Name("hop8_sum").SetCustomHandler([=](){
        run(stream,p,p,b,s,rank,t,16,1);
        return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
    });
    cmd.Run();
}
}
TORCH_LIBRARY(lxhop,m) {
    m.def("reduce(Tensor(a!) x, Tensor table, Tensor(b!) state, int rank) -> ()");
    m.impl("reduce",c10::DispatchKey::PrivateUse1,&scatter);
}
