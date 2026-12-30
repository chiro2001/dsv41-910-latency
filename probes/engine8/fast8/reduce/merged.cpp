#include "op.cpp"

extern "C" void all_ep(void*,U,U,U,U,U,U,U,U,U,U,int);
namespace {
void apply(at::TensorList xs,T y,const T& table,T state,int64_t rank) {
    TORCH_CHECK(xs.size()==7 && rank>=0 && rank<8);
    TORCH_CHECK(y.dim()==2 && y.size(0)==6 && y.size(1)==5120 && y.scalar_type()==at::kBFloat16 && y.is_contiguous());
    TORCH_CHECK(table.numel()==16 && table.scalar_type()==at::kLong && state.numel()==1024*1024 && state.scalar_type()==at::kByte);
    TORCH_CHECK(y.device()==table.device() && table.device()==state.device() && table.is_contiguous() && state.is_contiguous());
    auto arg=[&](int j,at::ScalarType type,at::IntArrayRef dims){
        auto a=xs[j];
        TORCH_CHECK(a.device()==y.device() && a.is_contiguous() && a.scalar_type()==type && a.sizes()==dims);
        return static_cast<U>(a.data_ptr());
    };
    U a=arg(0,at::kHalf,{72,5120}), b=arg(1,at::kFloat,{48,5120}), c=arg(2,at::kFloat,{36});
    U d=arg(3,at::kInt,{36}),e=arg(4,at::kInt,{36}),p=arg(5,at::kFloat,{6,6}),sh=arg(6,at::kBFloat16,{6,5120});
    U out=(U)y.data_ptr(),tb=(U)table.data_ptr(),s=(U)state.data_ptr();
    void* stream=c10_npu::getCurrentNPUStream().stream();
    at_npu::native::OpCommand cmd;
    cmd.Name("hop8_merge").SetCustomHandler([=](){
        all_ep(stream,a,b,c,d,e,p,out,sh,tb,s,rank);
        return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
    });
    cmd.Run();
}
}
TORCH_LIBRARY_FRAGMENT(lxhop,m) {
    m.def("combine(Tensor[] xs, Tensor(a!) y, Tensor table, Tensor(b!) state, int rank) -> ()");
    m.impl("combine",c10::DispatchKey::PrivateUse1,&apply);
}
