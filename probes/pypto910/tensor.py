"""Run an INT8 projection, residual and RMS normalization via PyPTO Tensor SIM."""
import os
import torch
import pypto

SOC = os.environ.get("PROBE_SOC", "Ascend910_9363")
M, K, N = 6, 128, 5120


@pypto.frontend.jit(
    runtime_options={"run_mode": pypto.RunMode.SIM},
    codegen_options={"soc_version": SOC},
)
def projection_norm(x: pypto.Tensor([], pypto.DT_INT8),
                    w: pypto.Tensor([], pypto.DT_INT8),
                    residual: pypto.Tensor([], pypto.DT_FP32),
                    result: pypto.Tensor([], pypto.DT_FP32)):
    pypto.set_cube_tile_shapes([16, 16], [64, 128], [128, 256])
    pypto.set_vec_tile_shapes(8, 512)
    mm = pypto.matmul(x, w, pypto.DT_INT32)
    z = pypto.cast(mm, pypto.DT_FP32) * 0.0625 + residual
    mean_square = pypto.sum(z * z, dim=-1, keepdim=True) / 5120.0
    result[:] = z / pypto.sqrt(mean_square + 1e-6)


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.manual_seed(910)
    x = torch.randint(-10, 11, (M, K), dtype=torch.int8)
    w = torch.randint(-10, 11, (K, N), dtype=torch.int8)
    r = torch.randn(M, N)
    y = torch.full_like(r, torch.nan)
    z = (x.float() @ w.float()) * 0.0625 + r
    ref = z / (z.square().mean(-1, keepdim=True) + 1e-6).sqrt()
    print("Tensor SIM", SOC, (M, K, N), flush=True)
    projection_norm(x, w, r, y)
    print("finite", int(y.isfinite().sum()), "max_abs", (ref-y).abs().max().item(), flush=True)
    torch.testing.assert_close(y, ref, rtol=1e-4, atol=1e-5)
    print("PASS", flush=True)
