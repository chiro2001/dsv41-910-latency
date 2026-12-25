"""Characterize Ascend dynamic quantization rounding for the attention prologue."""
import torch
import torch_npu
import triton910


def check(plan):
    torch.set_num_threads(3)
    d = plan.device
    n = 512
    x = torch.randn(n, 1792, dtype=torch.bfloat16, device=d)
    gamma = torch.ones(1280, dtype=torch.bfloat16, device=d)
    norm = plan.rms(x[:, :1280].contiguous(), gamma)
    ref, scale = plan.quant(norm)
    ref, scale, q = ref.cpu(), scale.cpu(), norm.cpu().float()
    maximum = q.abs().amax(1, keepdim=True)
    unit = maximum / 127
    print("scale diff", (unit[:, 0] != scale).sum(), (maximum[:, 0] * (1 / 127) != scale).sum())
    vals = {"div": q / unit, "times": q * (127. / maximum), "mul_div": (q * 127.) / maximum,
            "div_mul": (q / maximum) * 127., "recip": q * unit.reciprocal(),
            "ref_scale": q / scale[:,None], "ref_scale_mul": q * scale[:,None].reciprocal(),
            "recip_mul": q * (maximum.reciprocal() * 127.)}
    for label, val in vals.items():
        a = val.round().to(torch.int8)
        b = val.half().round().to(torch.int8)
        print(label, "mismatch", int((a != ref).sum()), int((b != ref).sum()))
    dst = torch.empty(n, 512, dtype=torch.bfloat16, device=d)
    slots = torch.arange(n, device=d, dtype=torch.int32)
    rope = torch.randn(n, 64, dtype=torch.float32, device=d)
    kv_gain = torch.ones(512, dtype=torch.bfloat16, device=d)
    out, s = triton910.split_norm(x, gamma, kv_gain, (rope, rope), dst, slots)
    out, s = out.cpu(), s.cpu()
    print("fused mismatch", int((out != ref).sum()), "max_delta", int((out - ref).abs().max()),
          "scale mismatch", int((s != scale).sum()), "max_delta", float((s - scale).abs().max()))
    idx = torch.where(out != ref)
    for row, col in list(zip(*idx))[:8]:
        print(row.item(), col.item(), "input", q[row, col].item(), maximum[row, 0].item(),
              "s", s[row].item(), scale[row].item(), "result", out[row, col].item(), ref[row, col].item())
