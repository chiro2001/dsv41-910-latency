"""单请求 T6 双取行及 T5 词内前缀。设备入口依赖 PyTorch 和 Triton。"""
import torch
import triton
import triton.language as tl


@triton.jit
def _copy_two(local, full, indices, out_local, out_full, fault,
              GROUPS: tl.constexpr, SMALL: tl.constexpr, LARGE: tl.constexpr):
    pid = tl.program_id(0)
    row, part = pid // GROUPS, pid % GROUPS
    raw = tl.load(indices + row)
    src = tl.where(raw < 0, raw + 6, raw)
    if (src < 0) | (src >= 6):
        tl.store(fault + pid, 1)
        return
    i = part * SMALL + tl.arange(0, SMALL)
    j = part * LARGE + tl.arange(0, LARGE)
    a = tl.load(local + src * 16160 + i, mask=i < 16160, other=0)
    b = tl.load(full + src * 129280 + j, mask=j < 129280, other=0)
    tl.store(out_local + row * 16160 + i, a, mask=i < 16160)
    tl.store(out_full + row * 129280 + j, b, mask=j < 129280)


def take_rows(local, full, indices, fault, groups=8):
    """fault 由调用方预先清零。非法源行不写输出，非零故障时必须丢弃结果。"""
    if groups not in (8, 16, 32) or type(groups) is not int:
        raise ValueError("每行分组数无效")
    for tensor, shape, dtypes in (
        (local, (6, 16160), (torch.bfloat16,)),
        (full, (6, 129280), (torch.bfloat16,)),
        (indices, (6,), (torch.int32, torch.int64)),
        (fault, (192,), (torch.int32,)),
    ):
        if (tensor.shape != shape or tensor.dtype not in dtypes or
                tensor.device != local.device or not tensor.is_contiguous()):
            raise ValueError("双取行要求同设备、连续存储和固定形状")
    a, b = torch.empty_like(local), torch.empty_like(full)
    _copy_two[(6 * groups,)](local, full, indices, a, b, fault,
                            GROUPS=groups, SMALL=16384 // groups, LARGE=131072 // groups)
    return a, b


@triton.jit
def _tree_1k(mass):
    # 正零和 (0,1] 内的正规 FP32 才走两级树，其余沿用后端的 cumsum。
    j = tl.arange(0, 1024)
    bits = mass.to(tl.int32, bitcast=True)
    unsafe = (bits != 0) & ((bits < 0x00800000) | (bits > 0x3f800000))
    if tl.max(unsafe.to(tl.int32), axis=0) != 0:
        prefix = tl.cumsum(mass, axis=0)
    else:
        local = mass
        for level in tl.static_range(5):
            h = 1 << level
            src = (j // (2 * h)) * (2 * h) + h - 1
            local = tl.where((j & h) != 0, local + tl.gather(local, src, 0), local)
        totals = local
        for level2 in tl.static_range(5):
            h2 = 32 << level2
            src2 = (j // (2 * h2)) * (2 * h2) + h2 - 1
            totals = tl.where((j & h2) != 0, totals + tl.gather(totals, src2, 0), totals)
        carry = tl.gather(totals, tl.maximum((j // 32) * 32 - 1, 0), 0)
        prefix = tl.where(j >= 32, carry + local, local)
    return prefix


@triton.jit
def guarded_prefix(mass, threshold):
    """在采样核内调用，输入为一个 1024 元素 FP32 细块及其标量阈值。"""
    j = tl.arange(0, 1024)
    approx = mass
    for level in tl.static_range(10):
        offset = 1 << level
        other = tl.gather(approx, tl.maximum(j - offset, 0), 0)
        approx = approx + tl.where(j >= offset, other, 0.)
    gap = tl.min(tl.abs(approx - threshold), axis=0)
    if gap <= tl.abs(threshold) * 0.000075 + 2.0e-34:
        prefix = _tree_1k(mass)
    else:
        prefix = approx
    return prefix
