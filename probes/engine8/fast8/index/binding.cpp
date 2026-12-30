#include <torch/library.h>
#include <ATen/ATen.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <array>
#include <acl/acl_rt.h>

namespace {
using T=at::Tensor;
using U=uint8_t*;
extern "C" void ixsort(void*,int,int,int,int,int,int,int,U*);
std::tuple<T,T,T,T> run(const T& q,const T& k,const T& w,const T& qs,const T& ks,const T& table,const T& seq,const T& residual,const T& cand,const T& lens,const T& meta,const T& positions,const T& indices,const T& counts,int64_t mode,const std::optional<T>& pre,const std::optional<T>& shared) {
    auto check=[&](const T& x,at::ScalarType dtype) {
        TORCH_CHECK(x.device()==q.device() && x.scalar_type()==dtype);
        return reinterpret_cast<U>(x.data_ptr());
    };
    const int pages=k.size(0),rows=k.size(1),cols=table.numel();
    TORCH_CHECK(q.sizes()==at::IntArrayRef({6,32,128}) && q.is_contiguous());
    TORCH_CHECK(w.numel()==192 && qs.numel()==192 && w.is_contiguous() && qs.is_contiguous());
    TORCH_CHECK(k.dim()==4 && k.size(2)==1 && k.size(3)==128 && k.stride(3)==1 && k.stride(1)==128);
    TORCH_CHECK(ks.dim()==3 && ks.size(0)==pages && ks.size(1)==rows && ks.size(2)==1 && ks.stride(1)==1);
    TORCH_CHECK(pages>0 && pages<65536 && (rows==128 || rows==64));
    TORCH_CHECK(k.stride(0)>=rows*128 && k.stride(0)<(1<<25) && ks.stride(0)>=rows && ks.stride(0)<(1<<25));
    TORCH_CHECK(cols>0 && cols<=64 && table.is_contiguous() && seq.numel()==1 && residual.numel()==1);
    TORCH_CHECK(cand.is_contiguous() && cand.numel()==6*2048 && lens.is_contiguous() && lens.numel()==6);
    TORCH_CHECK(meta.numel()==1024 && meta.is_contiguous());
    TORCH_CHECK(!pre || ((shared || rows==64) && cols==64 && pre->numel()==3072 && pre->is_contiguous()));
    TORCH_CHECK(!shared || (shared->numel()==8192 && shared->is_contiguous()));
    TORCH_CHECK(!pre || (pre->scalar_type()==at::kHalf && pre->device()==q.device()));
    TORCH_CHECK(!shared || (shared->scalar_type()==at::kHalf && shared->device()==q.device()));
    auto scale_cache=shared?*shared:at::empty({8192},qs.options());
    auto weights=pre?*pre:at::empty({6,32,16},qs.options());
    auto score=at::empty({6,8192},q.options().dtype(at::kFloat));
    auto result=at::empty({6,1,512},q.options().dtype(at::kInt));
    auto partial=at::empty({6,16,1024},q.options().dtype(at::kFloat));
    const int stride=k.stride(0),ss=ks.stride(0);
    int diag=mode&16;
    TORCH_CHECK(!diag || pre);
    mode&=~16;
    TORCH_CHECK((mode==4 && rows==128)||mode==0);
    auto blocks=mode==4?at::empty_like(cand):at::empty({0},cand.options());
    auto lengths=mode==4?at::empty_like(lens):at::empty({0},lens.options());
    TORCH_CHECK(positions.is_contiguous() && positions.numel()==6 && (positions.scalar_type()==at::kInt||positions.scalar_type()==at::kLong));
    TORCH_CHECK(indices.is_contiguous() && indices.numel()==6*512 && counts.is_contiguous() && counts.numel()==6);
    int wide=positions.scalar_type()==at::kLong;
    std::array<U,21> ptrs={check(q,at::kChar),check(k,at::kChar),check(w,at::kHalf),check(qs,at::kHalf),check(ks,at::kHalf),
        check(table,at::kInt),check(seq,at::kInt),check(residual,at::kInt),check(cand,at::kInt),check(lens,at::kInt),check(weights,at::kHalf),
        check(score,at::kFloat),check(result,at::kInt),check(partial,at::kFloat),check(scale_cache,at::kHalf),check(meta,at::kInt),check(blocks,at::kInt),check(lengths,at::kInt),check(positions,positions.scalar_type()),check(indices,at::kInt),check(counts,at::kInt)};
    const int branch=int(mode)+(pre?8:0)+diag;
    auto stream=c10_npu::getCurrentNPUStream().stream();
    at_npu::native::OpCommand cmd;
    cmd.Name("lx_qli6").SetCustomHandler([=]() {
        auto args=ptrs;
        ixsort(stream,rows,pages,stride,ss,cols,branch,wide,args.data());
        return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
    });
    cmd.Run();
    return {score,result,blocks,lengths};
}
}
TORCH_LIBRARY(lx_ixsort,m) {
    m.def("run(Tensor q, Tensor k, Tensor w, Tensor qs, Tensor ks, Tensor table, Tensor seq, Tensor residual, Tensor cand, Tensor lens, Tensor meta, Tensor positions, Tensor(a!) indices, Tensor(b!) counts, int mode, Tensor? pre=None, Tensor(c!)? shared=None) -> (Tensor,Tensor,Tensor,Tensor)");
    m.impl("run",c10::DispatchKey::PrivateUse1,&run);
}
