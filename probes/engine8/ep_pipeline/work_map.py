"""四分片 W1 到独立 W2 的逐核工作量，用于核对插桩元数据。"""
import numpy as np


def layout(labels):
    """最后一维为原 token 序的 36 个相对专家号，组外记 255。"""
    if labels.shape[-1:] != (36,) or labels.dtype.kind not in 'ui':
        raise ValueError("需要 6×6 个整数专家号")
    e = labels.reshape(-1, 36)
    if not (((e >= 0) & (e < 192)) | (e == 255)).all():
        raise ValueError("四路相对专家号越界")
    sorted_token = np.sort(e.reshape(-1, 6), axis=1)
    if ((sorted_token[:, 1:] == sorted_token[:, :-1]) & (sorted_token[:, 1:] != 255)).any():
        raise ValueError("同一 token 路由到重复专家")
    hist = np.zeros((len(e), 256), dtype=np.int32)
    np.add.at(hist, (np.arange(len(e))[:, None], e), 1)
    # 仅对活跃专家做稳定的升序编号。最后填哨兵供计数为零的组使用。
    jobs = np.full((len(e), 40), 255, dtype=np.int32)
    row, eid = np.nonzero(hist[:, :192])
    count = np.bincount(row, minlength=len(e))[:, None]
    start = count[:, 0].cumsum() - count[:, 0]
    jobs[row, np.arange(len(row))-start[row]] = eid
    here = (jobs < 48).sum(1, keepdims=True)
    lane = np.arange(24)
    wave, tail = divmod(count, 4)
    block = lane//6
    # 四专家整波，每组 6 核各 192 列。末波按 18、20、18 核铺满 1152 列。
    size = np.choose(tail, (0, 18, 10, 6))
    active = lane < tail*size
    offset = lane//np.maximum(size, 1)
    last_slot = np.where(active, 4*wave+offset, 4*(wave-1)+block)
    first_slot = np.where(wave > 0, block, offset)
    nj = wave+active
    rows = np.arange(len(e))[:, None]
    first = np.where(nj, jobs[rows, first_slot], 255)
    last = np.where(nj, jobs[rows, last_slot], 255)
    width = np.select([active & (tail == 1), active & (tail == 2)],
                      [64, np.where(lane%5 == 4, 64, 128)], np.where(nj, 192, 0))
    col = np.select([active & (tail == 1), active & (tail == 2)],
                    [64*lane, lane//5%2*576 + lane%5*128], lane%6*192)
    owners = (np.minimum(wave, (here+3-block)//4) + (active & (last < 48)))
    w1 = dict(jobs=nj, waves=wave, tail_n=tail, local_jobs=owners, first_eid=first,
              last_eid=last, last_w=width, col=col)
    # W2 每三核轮转首个专家。若跳过全部本地专家，回到第一个，不能按余数处理。
    rot = np.arange(20)//3
    head = np.where(rot < here, rot, 0)
    before = np.cumsum(hist[:, :48], axis=1)-hist[:, :48]
    first = np.where(here > 0, jobs[rows, head], 255)
    last = np.where(here > 0, jobs[rows, np.where(head > 0, head-1, here-1)], 255)
    w2 = dict(head_eid=first, last_eid=last, head_row=before[rows, np.where(here, first, 0)],
              n_experts=here, n_blocks=here, total_m=2*hist[:, :48].sum(1, keepdims=True),
              max_expert_m=2*hist[:, :48].max(1, keepdims=True))

    def restore(d, n):
        return {k: np.broadcast_to(v, (len(e), n)).reshape(*labels.shape[:-1], n)
                for k, v in d.items()}
    return restore(w1, 24), restore(w2, 20)
