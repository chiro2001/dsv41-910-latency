#include <ATen/ATen.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/FormatHelper.h>
#include <torch_npu/csrc/framework/OpCommand.h>

extern "C" void lx_route_launch(void*, uint32_t, uint32_t, uint32_t, uint8_t*, uint8_t*,
                                uint8_t*, uint8_t*, uint8_t*, uint8_t*, bool);
extern "C" void lx_tail_launch(void*, uint32_t, uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint8_t*);

namespace {
constexpr int64_t H = 5120;
using Tensor = at::Tensor;
using DispatchOut = std::tuple<Tensor, Tensor, Tensor, Tensor>;

inline uint8_t* ptr(const Tensor& t) {
    return static_cast<uint8_t*>(t.data_ptr());
}

void check(const Tensor& t, at::Device device, at::ScalarType dtype, at::IntArrayRef shape) {
    TORCH_CHECK(device.type() == c10::DeviceType::PrivateUse1 && t.device() == device,
                "A3 MoE tensors must be on the same NPU");
    TORCH_CHECK(t.scalar_type() == dtype && t.sizes() == shape && t.is_contiguous() &&
                    at_npu::native::FormatHelper::IsBaseFormatType(t),
                "Expected contiguous ND ", dtype, " ", shape, ", got ", t.scalar_type(), " ", t.sizes());
}

int64_t topk(int64_t t) {
    TORCH_CHECK(t == 5 || t == 6, "Only a 6x6 target or a 5x3 draft is supported");
    return t == 5 ? 3 : 6;
}

DispatchOut dispatch(const Tensor& x, const Tensor& ids, int64_t first, int64_t count, bool split) {
    int64_t t = x.size(0), k = topk(t), n = t*k;
    check(x, x.device(), at::kBFloat16, {t, H});
    check(ids, x.device(), at::kInt, {t, k});
    TORCH_CHECK(first >= 0 && first < 384 && count > 0 && count <= 384-first,
                "Invalid expert range on A3");
    auto q = at::empty({n, H}, x.options().dtype(at::kChar));
    auto idx = at::empty({n}, x.options().dtype(at::kInt));
    TORCH_CHECK(!split || first == 0, "Packed dispatch requires EP1");
    auto groups = split ? at::empty_like(idx) : at::empty({count}, x.options().dtype(at::kLong));
    auto scales = at::empty({n}, x.options().dtype(at::kFloat));
    auto stream = c10_npu::getCurrentNPUStream();
    TORCH_CHECK(stream.device_index() == x.device().index(), "A3 dispatch on wrong NPU stream");
    // Capture raw pointers on the producer. Launch on the ordered PTA consumer
    // so the call also replays in an ACL graph with TASK_QUEUE_ENABLE=1.
    auto submit = [=, a=ptr(x), b=ptr(ids), c=ptr(q), d=ptr(idx), e=ptr(groups), f=ptr(scales)]() -> int {
        lx_route_launch(stream.stream(false), t, first, count, a, b, c, d, e, f, split);
        return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
    };
    at_npu::native::OpCommand::RunOpApiV2("LxA3Dispatch", submit);
    return {q, idx, groups, scales};
}

Tensor combine(const Tensor& down, const Tensor& idx, const Tensor& probs, const Tensor& shared) {
    int64_t t = shared.size(0), k = topk(t);
    check(shared, shared.device(), at::kBFloat16, {t, H});
    check(down, shared.device(), at::kBFloat16, {t*k, H});
    check(idx, shared.device(), at::kInt, {t*k});
    check(probs, shared.device(), at::kFloat, {t, k});
    auto y = at::empty_like(shared);
    auto stream = c10_npu::getCurrentNPUStream();
    TORCH_CHECK(stream.device_index() == shared.device().index(), "A3 combine on wrong NPU stream");
    auto submit = [=, a=ptr(down), b=ptr(idx), c=ptr(probs), d=ptr(shared), e=ptr(y)]() -> int {
        lx_tail_launch(stream.stream(false), t, a, b, c, d, e);
        return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
    };
    at_npu::native::OpCommand::RunOpApiV2("LxA3Combine", submit);
    return y;
}
}  // namespace

TORCH_LIBRARY(lx_a3_moe, lib) {
    lib.def("dispatch(Tensor x, Tensor ids, int first, int count, bool split=False) -> (Tensor, Tensor, Tensor, Tensor)");
    lib.def("combine(Tensor down, Tensor idx, Tensor probs, Tensor shared) -> Tensor");
}

TORCH_LIBRARY_IMPL(lx_a3_moe, PrivateUse1, lib) {
    lib.impl("dispatch", TORCH_FN(dispatch));
    lib.impl("combine", TORCH_FN(combine));
}
