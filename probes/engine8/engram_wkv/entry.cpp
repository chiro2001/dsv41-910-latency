#include <ATen/ATen.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/FormatHelper.h>
#include <torch_npu/csrc/framework/OpCommand.h>

extern "C" void lxr_limited_wkv_launch(void*, uint8_t*, uint8_t*, uint8_t*, uint8_t*, int, int);

namespace {
using at::Tensor;

Tensor run(const Tensor& x, const Tensor& w, const Tensor& meta, int64_t cores) {
    TORCH_CHECK(cores >= 1 && cores <= 24, "Invalid WKV Cube count");
    TORCH_CHECK(meta.dim() == 2 && meta.size(1) == 4 && meta.size(0) >= 58 && meta.size(0) <= 232);
    const int tiles = static_cast<int>(meta.size(0));
    TORCH_CHECK(meta.scalar_type() == at::kInt);
    TORCH_CHECK(x.scalar_type() == at::kBFloat16 && x.sizes() == at::IntArrayRef({6,6144}));
    TORCH_CHECK(w.scalar_type() == x.scalar_type());
    TORCH_CHECK(w.sizes() == at::IntArrayRef({tiles,24,16,4,16,16}));
    auto stream = c10_npu::getCurrentNPUStream();
    TORCH_CHECK(x.device().type() == c10::DeviceType::PrivateUse1 && stream.device_index() == x.device().index());
    auto ptr = [&](const Tensor& v) {
        TORCH_CHECK(v.device() == x.device() && v.is_contiguous() && reinterpret_cast<uintptr_t>(v.data_ptr()) % 32 == 0);
        TORCH_CHECK(at_npu::native::FormatHelper::IsBaseFormatType(v));
        return static_cast<uint8_t*>(v.data_ptr());
    };
    auto y = at::empty({6,3712}, x.options());
    auto px = ptr(x), pw = ptr(w), pm = ptr(meta), py = ptr(y);
    auto raw = stream.stream();
    at_npu::native::OpCommand cmd;
    cmd.Name("lxr_limited_wkv").SetCustomHandler([=]() {
        lxr_limited_wkv_launch(raw, px, pw, pm, py, tiles, static_cast<int>(cores));
        return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
    });
    cmd.Run();
    return y;
}
}

TORCH_LIBRARY(lxr_limited_wkv, m) {
    m.def("run(Tensor x, Tensor w, Tensor meta, int cores) -> Tensor");
    m.impl("run", c10::DispatchKey::PrivateUse1, &run);
}
