"""四路 W1 组内的相邻两路分担 W2。仅用于核对负载与回收位置。"""
import numpy as np


def delegate(labels, replicas):
    """每帧 6 token，各选 6 个相对专家号。组外用 255，组内本路排在最前。

    返回两组各 36 个字。第一组给出分担后的相对路号和 W2 权重下标。
    第二组给出原路合并所需的行号、原专家号、取数方向与逐 token 通知位。
    """
    if type(replicas) is not int or not 0 <= replicas <= 48:
        raise ValueError("邻路副本数应为 0 到 48 的整数")
    x = np.asarray(labels)
    if x.ndim < 1 or x.shape[-1] != 36 or x.dtype.kind not in "iu":
        raise ValueError("输入末维应为 36 个整数")
    if not (((x >= 0) & (x < 192)) | (x == 255)).all():
        raise ValueError("相对专家号越界")
    seq = np.sort(x.reshape(-1, 6), axis=1)
    if ((seq[:, :-1] == seq[:, 1:]) & (seq[:, :-1] != 255)).any():
        raise ValueError("同一 token 重复选择专家")
    rows = x.reshape(-1, 36).astype(np.int32)
    out = np.zeros((len(rows), 72), np.int32)
    for j, row in enumerate(rows):
        owner, eid = divmod(row, 48)
        worker = owner.copy()
        for base in (0, 2):
            a, b = (np.unique(eid[owner == k]) for k in (base, base + 1))
            heavy = base if len(a) >= len(b) else base + 1
            candidates = a if heavy == base else b
            move = candidates[candidates < replicas][:abs(len(a) - len(b)) // 2]
            worker[(owner == heavy) & np.isin(eid, move)] ^= 1
        key = np.where(owner < 4, worker*96 + eid + 48*(owner != worker), 65535)
        out[j, :36] = key
        for lane in (0, 1):
            take = np.flatnonzero(worker == lane)
            order = take[np.argsort(key[take], kind="stable")]
            for pos, src in enumerate(order):
                if owner[src] == 0:
                    out[j, 36 + src] = pos + 1 + (eid[src] << 8) + (lane << 16)
        # 通知位与该 token 的第一行共享一个字。先填完行号再更新通知。
        for src in np.flatnonzero((owner < 2) & (worker != owner)):
            out[j, 36 + src//6*6] |= 1 << (18 - int(owner[src]))
    return out.reshape(x.shape[:-1] + (72,))
