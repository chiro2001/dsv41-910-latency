// BF16 词表投影，单分片、无通信。
#include <ATen/ATen.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <cstdint>

namespace {
using P = uint8_t*;
using at::Tensor;

extern "C" void grouped_head_launch(void*, P, P, P, int, int, int, int);

Tensor project_batch(const Tensor& x, const Tensor& packed,
                   int64_t mode, int64_t flags, int64_t cores) {
    TORCH_CHECK(mode>=0 && mode<=(x.size(0)>32?3:1));
    TORCH_CHECK(flags >= 0 && flags <= 1, "flags must be 0 or 1, got ", flags);
    TORCH_CHECK(cores >= 1 && cores <= 24, "cores must be in [1, 24], got ", cores);
    constexpr int w = 64, n = 16160, k = 5120;
    auto s = c10_npu::getCurrentNPUStream();
    auto stream = s.stream();
    TORCH_CHECK(x.device().index() == s.device_index() && x.device() == packed.device(),
                "x and packed must reside on current NPU device");
    TORCH_CHECK(x.scalar_type() == at::kBFloat16 && packed.scalar_type() == at::kBFloat16,
                "x and packed must be bfloat16");
    TORCH_CHECK(x.dim() == 2 && x.size(1) == k && x.is_contiguous() && packed.is_contiguous(),
                "x must be contiguous [rows, 5120] and packed must be contiguous");
    TORCH_CHECK((reinterpret_cast<uintptr_t>(x.data_ptr()) % 32 == 0) &&
                (reinterpret_cast<uintptr_t>(packed.data_ptr()) % 32 == 0),
                "x and packed must be 32-byte aligned");
    TORCH_CHECK(packed.dim() == 4 && packed.size(0) == (n + w - 1) / w
                && packed.size(1) == k / 16 && packed.size(2) == w && packed.size(3) == 16,
                "unexpected packed LM-head shape");
    int rows = static_cast<int>(x.size(0));
    TORCH_CHECK(rows==5||rows==6||rows==10||rows==12||rows==20||rows==24||rows==40||rows==48);
    auto y = at::empty({rows, n}, x.options());
    auto px = static_cast<P>(x.data_ptr());
    auto pw = static_cast<P>(packed.data_ptr());
    auto py = static_cast<P>(y.data_ptr());
    at_npu::native::OpCommand cmd;
    cmd.Name("vocab_batch_head").SetCustomHandler([=]() mutable {
        grouped_head_launch(stream, px, pw, py, rows,
                           static_cast<int>(mode), static_cast<int>(flags), static_cast<int>(cores));
        return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
    });
    cmd.Run();
    return y;
}
}  // namespace

TORCH_LIBRARY(vocab_batch, m) {
    m.def("project(Tensor x, Tensor packed, int mode, int flags, int cores) -> Tensor");
    m.impl("project", c10::DispatchKey::PrivateUse1, &project_batch);
}
