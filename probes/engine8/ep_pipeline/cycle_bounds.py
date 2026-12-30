"""用消息偏序估计八路同层时标的跨度。输入为已经通过代号和单路时序检查的设备 tick。"""
import numpy as np


def closure(bounds):
    """bounds[..., i, j] 为偏移量 o_j - o_i 的上界。"""
    u = bounds.copy()
    n = u.shape[-1]
    if u.shape[-2] != n or u.dtype != np.int64 or np.any(u.diagonal(axis1=-2, axis2=-1)):
        raise ValueError("需要对角为零的有符号 64 位方阵")
    for k in range(n):
        u = np.minimum(u, u[..., :, k, None] + u[..., None, k, :])
        if np.any(u.diagonal(axis1=-2, axis2=-1) < 0):
            raise ValueError("消息时序存在负环")
    return u


def align(v, f, include_act=True):
    """v 和 f 分别为激活和规约标记，前导维度可为步、层。"""
    if (v.shape[-3:] != (8, 36, 16) or f.shape[-3:] != (8, 24, 16)
            or v.shape[:-3] != f.shape[:-3] or v.dtype != np.int64 or f.dtype != np.int64):
        raise ValueError("时标形状或类型不匹配")
    u = np.zeros(f.shape[:-2] + (8,), dtype=np.int64)
    blocks = np.arange(24)
    role = v[..., 13]
    if np.any(f[..., 15] != 1) or np.any((role == 1).sum(-2) != 1):
        raise ValueError("规约失败或槽位没有唯一归属")
    for j in range(8):
        for i in range(8):
            if i == j:
                continue
            # 路 j、核 b 等到路 i 的通知，减路 i 在发布前读取的时标。
            slot = 5 + (((j + 7 - i) % 8 - blocks % 7) % 7)
            t = (f[..., j, blocks, slot] - f[..., i, :, 3]).min(-1)
            p = i ^ j
            if include_act and p <= 3:
                own = role[..., j, :] == 1
                if not np.array_equal(own, role[..., i, :] == p + 1):
                    raise ValueError("协作方向不匹配")
                diff = v[..., j, :, (0, 14, 15, 8)[p]] - v[..., i, :, 5]
                t = np.minimum(t, np.where(own, diff, np.iinfo(np.int64).max).min(-1))
            u[..., j, i] = t
    return closure(u)


def span(t, u):
    """返回最晚与最早的时差下界、上界、可严格判定为最晚的路。"""
    if t.dtype != np.int64 or t.shape[-1] != 8 or u.shape != t.shape + (8,):
        raise ValueError("每个事件需要八路时标和对应的偏移约束")
    delta = t[..., :, None] - t[..., None, :]
    lower = delta - u
    upper = delta + u.swapaxes(-1, -2)
    sure = (lower + np.eye(8, dtype=np.int64)).min(-1) > 0
    return lower.max((-1, -2)), upper.max((-1, -2)), sure
