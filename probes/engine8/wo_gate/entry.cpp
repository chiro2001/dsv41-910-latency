#include <ATen/ATen.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <array>
#include <vector>

using T = at::Tensor;
using U = uint8_t*;
extern "C" void launch_wo_gate(void*, U, U, U*, U, U, U, U, U, uint32_t, U, U, int);

namespace {
std::vector<T> run(const T& wo_x, const T& wo_w, const at::TensorList x,
                   const T& packed, const T& bias, int64_t first, int64_t plan) {
    TORCH_CHECK(wo_x.device().type() == c10::DeviceType::PrivateUse1);
    TORCH_CHECK(x.size() == 9 && wo_x.sizes() == at::IntArrayRef({6, 1024}) && wo_x.scalar_type() == at::kBFloat16 && wo_x.is_contiguous());
    TORCH_CHECK(wo_w.device()==wo_x.device() && plan>=0 && plan<4);
    TORCH_CHECK(first>=0 && first<384 && first%48==0);
    TORCH_CHECK(wo_w.numel() == 5120 * 1024 && wo_w.scalar_type() == at::kBFloat16 && wo_w.is_contiguous());
    const int n = 6, width = 384;
    std::array<U, 21> args{};
    auto check = [&](int pos, const T& v, at::ScalarType dtype, at::IntArrayRef shape) {
        TORCH_CHECK(v.device() == wo_x.device() && v.is_contiguous() && v.scalar_type() == dtype &&
                    v.sizes() == shape && reinterpret_cast<uintptr_t>(v.data_ptr()) % 32 == 0,
                    "bad wo_ng24 tensor ", pos);
        args[pos] = static_cast<U>(v.data_ptr());
    };
    check(0, x[0], at::kBFloat16, {n, 5120});
    check(1, x[1], at::kBFloat16, {n, 4, 5120});
    check(2, x[2], at::kFloat, {n, 4});
    check(3, x[3], at::kFloat, {n, 4});
    check(4, x[4], at::kFloat, {n, 4, 4});
    check(5, x[5], at::kFloat, {24, 20480});
    check(6, x[6], at::kFloat, {3});
    check(7, x[7], at::kFloat, {24});
    check(8, x[8], at::kBFloat16, {5120});
    check(15, packed, at::kBFloat16, {12, 320, 32, 16});
    check(17, bias, at::kFloat, {384});
    const int rawlen = n * (20480 + 20 * 32) + 20 * 256;
    auto bf = at::empty({n * 5 * 5120}, wo_x.options());
    auto fp = at::empty({160 + rawlen + n * width}, wo_x.options().dtype(at::kFloat));
    std::vector<T> out;
    out.push_back(bf.narrow(0, 0, n * 4 * 5120).view({n, 4, 5120}));
    out.push_back(bf.narrow(0, n * 4 * 5120, n * 5120).view({n, 5120}));
    out.push_back(fp.narrow(0, 0, n * 4).view({n, 4}));
    out.push_back(fp.narrow(0, 32, n * 16).view({n, 4, 4}));
    out.push_back(fp.narrow(0, 128, n * 4).view({n, 4}));
    auto scratch = fp.narrow(0, 160, rawlen);
    auto logits = fp.narrow(0, 160 + rawlen, n * width).view({n, width});
    for (int j = 0; j < 5; ++j) args[9 + j] = static_cast<U>(out[j].data_ptr());
    args[14] = static_cast<U>(scratch.data_ptr());
    args[16] = static_cast<U>(logits.data_ptr());
    auto ids = at::empty({48}, wo_x.options().dtype(at::kInt));
    auto scores = at::empty({6, 6}, bias.options());
    auto bits = at::empty({6, 5120}, wo_x.options().dtype(at::kChar));
    auto scale = at::empty({6}, bias.options());
    auto sq = at::empty({6, 5120}, wo_x.options().dtype(at::kChar));
    auto ss = at::empty({6}, bias.options());
    out.insert(out.end(), {logits, scores, ids, bits, scale, sq, ss});
    auto wox_p = static_cast<U>(wo_x.data_ptr()), wow_p = static_cast<U>(wo_w.data_ptr());
    auto i = static_cast<U>(ids.data_ptr()), v = static_cast<U>(scores.data_ptr());
    auto q = static_cast<U>(bits.data_ptr()), s = static_cast<U>(scale.data_ptr());
    auto sqp = static_cast<U>(sq.data_ptr()), ssp = static_cast<U>(ss.data_ptr());
    const auto stream = c10_npu::getCurrentNPUStream();
    TORCH_CHECK(stream.device_index() == wo_x.device().index());
    void* raw_stream = stream.stream();
    at_npu::native::OpCommand op;
    op.Name("lxr_wo_gate").SetCustomHandler([=]() {
        auto z = args;
        launch_wo_gate(raw_stream, wox_p, wow_p, z.data(), z[17], i, v, q, s,
                                     static_cast<uint32_t>(first), sqp, ssp, static_cast<int>(plan));
        return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
    });
    op.Run();
    return out;
}
}
TORCH_LIBRARY(lxr_wo_gate, m) {
    m.def("run(Tensor wo_x, Tensor wo_w, Tensor[] x, Tensor packed, Tensor bias, int first, int plan) -> Tensor[]");
    m.impl("run", c10::DispatchKey::PrivateUse1, &run);
}
