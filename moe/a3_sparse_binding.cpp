#include <ATen/ATen.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/FormatHelper.h>
#include <torch_npu/csrc/framework/OpCommand.h>

extern "C" void lx_pack_launch(void*, uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint8_t*,
                               uint32_t, uint32_t);
extern "C" void lx_sparse_gemm_launch(void*, uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint8_t*,
                                      uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t);
extern "C" void lx_merge_launch(void*, uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint8_t*,
                                uint32_t, uint32_t, uint32_t, uint32_t);

namespace {
using Tensor = at::Tensor;
using Pair = std::tuple<Tensor, Tensor>;

uint8_t* ptr(const Tensor& t) {
    return static_cast<uint8_t*>(t.data_ptr());
}

void check(const Tensor& t, at::Device dev, at::ScalarType type, at::IntArrayRef shape, bool base=true) {
    TORCH_CHECK(dev.type() == c10::DeviceType::PrivateUse1 && t.device() == dev,
                "Sparse MoE tensors must be on the same NPU");
    TORCH_CHECK(t.scalar_type() == type && t.sizes() == shape && t.is_contiguous()
                && at_npu::native::FormatHelper::IsBaseFormatType(t) == base,
                "Expected contiguous ", base ? "ND " : "NZ ", type, " ", shape,
                ", got ", t.scalar_type(), " ", t.sizes());
}

auto stream_for(const Tensor& x) {
    auto s = c10_npu::getCurrentNPUStream();
    TORCH_CHECK(s.device_index() == x.device().index(), "Wrong current NPU");
    return s;
}

void dims(int64_t m, int64_t k) {
    TORCH_CHECK((m == 15 || m == 36) && (k == 1152 || k == 2304 || k == 5120),
                "Unexpected small-M shape");
}

Pair pack(const Tensor& q, const Tensor& ids, const Tensor& idx) {
    const int64_t m = q.size(0), k = q.size(1), t = m == 15 ? 5 : 6;
    dims(m, k);
    check(q, q.device(), at::kChar, {m,k});
    check(ids, q.device(), at::kInt, {t, m/t});
    check(idx, q.device(), at::kInt, {m});
    auto packed = at::empty_like(q);
    auto info = at::empty_like(idx);
    auto stream = stream_for(q);
    auto submit = [=, a=ptr(q), b=ptr(ids), c=ptr(idx), d=ptr(packed), e=ptr(info)]() -> int {
        lx_pack_launch(stream.stream(false), a, b, c, d, e, m, k);
        return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
    };
    at_npu::native::OpCommand::RunOpApiV2("LxMsdPack", submit);
    return {packed, info};
}

Tensor gemm(const Tensor& q, const Tensor& info, const Tensor& w, const Tensor& scale, int64_t tile, int64_t schedule) {
    const int64_t m = q.size(0), k = q.size(1), e = w.size(0), n = w.size(2)*8;
    dims(m, k);
    TORCH_CHECK(schedule >= 0 && schedule <= 7, "Invalid A3 schedule");
    TORCH_CHECK(e > 0 && e <= 384 && (tile == 128 || tile == 256 || tile == 384 || tile == 512 ||
                  tile == 576 || tile == 640 || tile == 768 || tile == 1024),
                "Invalid number of experts or A3 tile width");
    TORCH_CHECK(k == 5120 ? (n == 2304 || n == 4608) : n == 5120,
                "Invalid A3 GEMM dimensions");
    check(q, q.device(), at::kChar, {m, k});
    check(info, q.device(), at::kInt, {m});
    check(w, q.device(), at::kInt, {e, k, n/8}, false);
    check(scale, q.device(), at::kLong, {e, 1, n});
    auto raw = at::empty({2*m, n}, q.options().dtype(at::kHalf));
    auto stream = stream_for(q);
    auto submit = [=, a=ptr(q), b=ptr(info), c=ptr(w), d=ptr(scale), f=ptr(raw)]() -> int {
        lx_sparse_gemm_launch(stream.stream(false), a, b, c, d, f, m, k, n, tile, e, schedule);
        return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
    };
    at_npu::native::OpCommand::RunOpApiV2("LxMsdGemm", submit);
    return raw;
}

Pair merge(const Tensor& raw, const Tensor& info, const Tensor& bias, const Tensor& scales, bool split) {
    const int64_t m = info.size(0), n = raw.size(1), e = bias.size(0);
    const bool down = n == 5120;
    TORCH_CHECK((m == 15 || m == 36) && e > 0 && e <= 384 && (n == 2304 || n == 4608 || down),
                "Invalid A3 merge dimensions");
    check(raw, raw.device(), at::kHalf, {2*m,n});
    check(info, raw.device(), at::kInt, {m});
    check(bias, raw.device(), at::kFloat, {e,n});
    check(scales, raw.device(), at::kFloat, {m});
    auto out = at::empty({m, down ? n : n/2}, raw.options().dtype(down ? at::kBFloat16 : at::kChar));
    auto ts = down ? scales : at::empty_like(scales);
    auto stream = stream_for(raw);
    auto submit = [=, a=ptr(raw), b=ptr(info), c=ptr(bias), d=ptr(scales), f=ptr(out), g=ptr(ts)]() -> int {
        lx_merge_launch(stream.stream(false), a, b, c, d, f, g, n, e, m, split);
        return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
    };
    at_npu::native::OpCommand::RunOpApiV2("LxMsdMerge", submit);
    return {out, ts};
}
}  // namespace

TORCH_LIBRARY(lx_a3_sparse, lib) {
    lib.def("pack(Tensor q, Tensor ids, Tensor idx) -> (Tensor, Tensor)");
    lib.def("gemm(Tensor q, Tensor info, Tensor weight, Tensor scale, int tile, int schedule=0) -> Tensor");
    lib.def("merge(Tensor raw, Tensor info, Tensor bias, Tensor(a) scales, bool split) -> (Tensor, Tensor(a))");
}

TORCH_LIBRARY_IMPL(lx_a3_sparse, PrivateUse1, lib) {
    lib.impl("pack", TORCH_FN(pack));
    lib.impl("gemm", TORCH_FN(gemm));
    lib.impl("merge", TORCH_FN(merge));
}
