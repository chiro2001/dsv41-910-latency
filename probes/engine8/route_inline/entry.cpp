#include <ATen/ATen.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <acl/acl.h>
#include <cstdint>

extern "C" void launch_top6(void *stream, uint8_t *logits, uint8_t *bias, uint8_t *ids, uint8_t *scores,
                            unsigned grid, unsigned policy);

namespace {
using at::Tensor;

void check(const Tensor &t, at::ScalarType type, at::IntArrayRef shape) {
    TORCH_CHECK(t.device().type() == c10::DeviceType::PrivateUse1 &&
                    t.device().index() == c10_npu::getCurrentNPUStream().device_index(),
                "Expected a tensor on the current NPU");
    TORCH_CHECK(t.scalar_type() == type && t.sizes().equals(shape) && t.is_contiguous(),
                "Unexpected Top6 tensor type, shape or strides");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(t.data_ptr()) % 32 == 0, "Expected 32-byte alignment");
}

void top6(const Tensor &logits, const Tensor &bias, Tensor ids, Tensor scores, int64_t grid,
          int64_t policy) {
    TORCH_CHECK((grid == 20 || grid == 24) && (policy == 1 || policy == 2),
                "Expected grid 20/24 and synchronization policy 1/2");
    check(logits, at::kFloat, {6, 384});
    check(bias, at::kFloat, {384});
    check(ids, at::kInt, {6, 6});
    check(scores, at::kFloat, {6, 6});
    for (const auto &input : {logits, bias}) {
        TORCH_CHECK(!input.is_alias_of(ids) && !input.is_alias_of(scores), "Input/output alias");
    }
    TORCH_CHECK(!ids.is_alias_of(scores), "Overlapping output storage");
    auto ptr = [](const Tensor &t) { return static_cast<uint8_t *>(t.data_ptr()); };
    auto stream = c10_npu::getCurrentNPUStream().stream();
    at_npu::native::OpCommand cmd;
    cmd.Name("DSV41RouteTop6Probe").SetCustomHandler([=]() {
        launch_top6(stream, ptr(logits), ptr(bias), ptr(ids), ptr(scores), grid, policy);
        TORCH_CHECK(aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL) == ACL_SUCCESS, "Top6 launch failed");
        return 0;
    });
    cmd.Run();
}
} // namespace

TORCH_LIBRARY(dsv41_route_probe, m) {
    m.def("run(Tensor logits, Tensor bias, Tensor(a!) ids, Tensor(b!) scores, int grid, int policy) -> ()");
    m.impl("run", c10::DispatchKey::PrivateUse1, &top6);
}
