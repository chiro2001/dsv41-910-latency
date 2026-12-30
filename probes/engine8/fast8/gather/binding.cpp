// Gather into the final TP layout on the current graph stream.
#include <torch/library.h>
#include <ATen/ATen.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <array>
#include <vector>
using T = at::Tensor;
using U = uint8_t*;
extern "C" void lx_gather_wire(void*,U,U,U,U,int,int,int,int);
namespace {
void gather_layout(T x,T y,const T& table,T state, int64_t rank, int64_t rows) {
    TORCH_CHECK(rank>=0 && rank<8 && (rows==1 || rows==5 || rows==6));
    TORCH_CHECK(x.scalar_type()==at::kBFloat16 && x.dim()==2 && y.dim()==2);
    TORCH_CHECK((rows==1 && x.size(0)==6 && x.size(1)==3712 && y.size(0)==48) ||
                (rows==5 && x.size(0)==5 && x.size(1)==16160 && y.size(0)==5) ||
                (rows==6 && x.size(0)==6 && x.size(1)==640 && y.size(0)==6));
    TORCH_CHECK(x.is_contiguous() && y.is_contiguous() && y.scalar_type()==x.scalar_type() && y.numel()==x.numel()*8);
    TORCH_CHECK(table.numel()==16 && table.scalar_type()==at::kLong && state.numel()==1024*1024 && state.scalar_type()==at::kByte);
    TORCH_CHECK(y.device()==x.device() && x.device()==table.device() && table.device()==state.device() && table.is_contiguous() && state.is_contiguous());
    const int64_t n=x.numel()*x.element_size();
    TORCH_CHECK(n%(rows*32)==0 && n>=960 && n<=491520);
    const int units=n/(rows*32);
    U p=(U)x.data_ptr(),q=(U)y.data_ptr(),b=(U)table.data_ptr(),s=(U)state.data_ptr();
    void* stream=c10_npu::getCurrentNPUStream().stream();
    at_npu::native::OpCommand cmd;
    cmd.Name("gather8").SetCustomHandler([=](){
        lx_gather_wire(stream,p,q,b,s,rank,rows,units,0);
        return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
    });
    cmd.Run();
}
}
TORCH_LIBRARY(lxwire,m) {
    m.def("run(Tensor x, Tensor(a!) y, Tensor table, Tensor(b!) state, int rank, int rows) -> ()");
    m.impl("run",c10::DispatchKey::PrivateUse1,&gather_layout);
}
