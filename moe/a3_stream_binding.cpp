#include <ATen/ATen.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/FormatHelper.h>
#include <torch_npu/csrc/framework/OpCommand.h>

extern "C" void lx_stream_gemm_launch(void*, uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint8_t*,
                                      uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t);
namespace {
using Tensor = at::Tensor;

uint8_t* ptr(const Tensor& t) {
    return static_cast<uint8_t*>(t.data_ptr());
}

void check(const Tensor& t, at::Device dev, at::ScalarType type, at::IntArrayRef shape, bool base=true) {
    TORCH_CHECK(dev.type() == c10::DeviceType::PrivateUse1 && t.device() == dev,
                "Streaming MoE tensors must be on the same NPU");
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

Tensor gemm(const Tensor& q, const Tensor& info, const Tensor& w, const Tensor& scale, int64_t tile, int64_t schedule) {
    const int64_t m = q.size(0), k = q.size(1), e = w.size(0), n = w.size(2)*8;
    dims(m, k);
    TORCH_CHECK(schedule >= 0 && schedule <= 7, "Invalid A3 schedule");
    TORCH_CHECK(e > 0 && e <= 384, "Invalid expert count");
    TORCH_CHECK((k == 5120 && n == 2304 && (tile == 64 || tile == 128 || tile == 192 ||
                  tile == 256 || tile == 384 || tile == 768)) ||
                (k == 1152 && n == 5120 && (tile == 256 || tile == 512 || tile == 640 || tile == 1024)),
                "Unsupported stream shape or tile");
    check(q, q.device(), at::kChar, {m, k});
    check(info, q.device(), at::kInt, {m});
    check(w, q.device(), at::kInt, {e, k, n/8}, false);
    check(scale, q.device(), at::kLong, {e, 1, n});
    auto raw = at::empty({2*m, n}, q.options().dtype(at::kHalf));
    auto stream = stream_for(q);
    auto submit = [=, a=ptr(q), b=ptr(info), c=ptr(w), d=ptr(scale), f=ptr(raw)]() -> int {
        lx_stream_gemm_launch(stream.stream(false), a, b, c, d, f, m, k, n, tile, e, schedule);
        return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
    };
    at_npu::native::OpCommand::RunOpApiV2("LxStreamGemm", submit);
    return raw;
}

}  // namespace

TORCH_LIBRARY(lx_a3_stream, lib) {
    lib.def("gemm(Tensor q, Tensor info, Tensor weight, Tensor scale, int tile, int schedule=0) -> Tensor");
}

TORCH_LIBRARY_IMPL(lx_a3_stream, PrivateUse1, lib) {
    lib.impl("gemm", TORCH_FN(gemm));
}
