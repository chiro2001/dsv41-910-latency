// One shifted mHC boundary plus the projection that consumes its BF16 output.
#include <torch/library.h>
#include <ATen/ATen.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <array>
#include <vector>
using T = at::Tensor;
using U = uint8_t*;
extern "C" void launch_gate_route_quant(void*,int,int,U*,U,U,U,U,U,uint32_t,uint32_t,uint32_t);
namespace {
std::vector<T> serve(const at::TensorList x, const T& packed, const T& bias, int64_t first, const T& tokens,const T& vision,int64_t lo) {
    TORCH_CHECK(x.size()==9 && x[0].dim()==2);
    const int n=x[0].size(0);
    TORCH_CHECK(n==5 || n==6);
    const int width=n==6 ? 384 : 128;
    std::array<U,21> args{};
    auto check=[&](int pos,const T& v,at::ScalarType dtype,at::IntArrayRef shape) {
        TORCH_CHECK(v.device()==x[0].device() && v.is_contiguous() && v.scalar_type()==dtype &&
                    v.sizes()==shape && reinterpret_cast<uintptr_t>(v.data_ptr())%32==0,
                    "bad boundary tensor ",pos," ",v.sizes()," ",v.dtype());
        args[pos]=static_cast<U>(v.data_ptr());
    };
    check(0,x[0],at::kBFloat16,{n,5120});
    check(1,x[1],at::kBFloat16,{n,4,5120});
    check(2,x[2],at::kFloat,{n,4});
    check(3,x[3],at::kFloat,{n,4});
    check(4,x[4],at::kFloat,{n,4,4});
    check(5,x[5],at::kFloat,{24,20480});
    check(6,x[6],at::kFloat,{3});
    check(7,x[7],at::kFloat,{24});
    check(8,x[8],at::kBFloat16,{5120});
    std::vector<T> out;

    TORCH_CHECK(n==6 && width==384 && first>=0 && first<=336 && first%48==0);
    const int rawlen=n*(20480+20*32)+20*256;
    T scratch,logits;
    check(15,packed,at::kBFloat16,{12,320,32,16});
    check(17,bias,at::kFloat,{384});
    TORCH_CHECK(tokens.device()==x[0].device() && tokens.is_contiguous() && tokens.numel()==6);
    TORCH_CHECK(tokens.scalar_type()==at::kInt || tokens.scalar_type()==at::kLong);
    TORCH_CHECK(lo>0 && lo<2147483643);
    args[18]=static_cast<U>(tokens.data_ptr());
    check(19,vision,at::kFloat,{384});
    uint32_t wide=tokens.scalar_type()==at::kLong;
    {
        auto bf=at::empty({n*5*5120},x[0].options());
        auto fp=at::empty({160+rawlen+n*width},x[0].options().dtype(at::kFloat));
        out.push_back(bf.narrow(0,0,n*4*5120).view({n,4,5120}));
        out.push_back(bf.narrow(0,n*4*5120,n*5120).view({n,5120}));
        out.push_back(fp.narrow(0,0,n*4).view({n,4}));
        out.push_back(fp.narrow(0,32,n*16).view({n,4,4}));
        out.push_back(fp.narrow(0,128,n*4).view({n,4}));
        scratch=fp.narrow(0,160,rawlen);
        logits=fp.narrow(0,160+rawlen,n*width).view({n,width});
        for(int j=0;j<5;++j) args[9+j]=static_cast<U>(out[j].data_ptr());
        args[14]=static_cast<U>(scratch.data_ptr());
        args[16]=static_cast<U>(logits.data_ptr());

    }
    TORCH_CHECK(args[10]==args[9]+6*4*5120*2);
    TORCH_CHECK(args[12]==args[11]+32*sizeof(float) && args[13]==args[11]+128*sizeof(float));
    TORCH_CHECK(args[14]==args[11]+160*sizeof(float));
    TORCH_CHECK(args[16]==args[14]+rawlen*sizeof(float));
    auto ids=at::empty({48},x[0].options().dtype(at::kInt));
    auto scores=at::empty({6,6},bias.options());
    auto bits=at::empty({6,5120},x[0].options().dtype(at::kChar));
    auto scale=at::empty({6},bias.options());
    out.insert(out.end(),{logits,scores,ids,bits,scale});
    auto i=static_cast<U>(ids.data_ptr()), v=static_cast<U>(scores.data_ptr());
    auto q=static_cast<U>(bits.data_ptr()), s=static_cast<U>(scale.data_ptr());
    const auto stream=c10_npu::getCurrentNPUStream();
    TORCH_CHECK(stream.device_index()==x[0].device().index());
    void* raw_stream=stream.stream();
    at_npu::native::OpCommand op;
    op.Name("lxr_gate_route_quant").SetCustomHandler([=]() {
        auto z=args;
        launch_gate_route_quant(raw_stream,6,384,z.data(),z[17],i,v,q,s,first,lo,wide);
        return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
    });
    op.Run();
    return out;
}
}
TORCH_LIBRARY(lxr_gq24,m) {
    m.def("serve(Tensor[] x, Tensor packed, Tensor bias, int first, Tensor tokens, Tensor vision, int lo) -> Tensor[]");
    m.impl("serve",c10::DispatchKey::PrivateUse1,&serve);
}
